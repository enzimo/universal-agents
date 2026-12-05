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
from strands import Agent
from strands.models.model import Model as _StrandsModel

from custom_agents import access_runtime, durable_wait_runtime, timed_wait_runtime
from custom_agents.access_workflows import workflow_service_for
from custom_agents.sdk.strands.changes_first import DurableWaitStopHook
from custom_agents.task_human_interaction_blockers import (
    TIMED_WAIT_BLOCKER,
    clear_human_interaction_blocker,
    get_human_interaction_blocker,
)
from custom_agents import tool_setup_run_runtime
from custom_agents.runtime_recovery import recover_runtime_after_restart
from custom_agents.task_manager import TaskManager
from custom_agents.tool_setup_runs import TOOL_SETUP_RUN_KIND
from custom_messages.contracts.access_v2 import AccessRequestStatus, AccessReviewChoice
from custom_messages.enums import ProgressState
from access_catalog.catalog import CatalogSource
from access_catalog.instance_tools import write_instance_tool
from access_control.proposals import ProposalCompiler
from custom_messages.contracts.access_v2 import AccessProposalV1, ProposedHttpToolV1
from custom_messages.contracts.tool_setup_spec_v1 import ExternalSetupStepV1, ToolSetupSpecV1
from custom_tools.providers import access_workflows as workflow_tools
from custom_tools.providers import timed_waits
from custom_tools.providers.tool_setup import set_up_tools
from custom_tools.runtime_context import DurableWaitRequest, pending_durable_wait, task_work
from tests.task_work_support import set_agent_ref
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


def start(agent, tool_ids, **kwargs) -> tuple[ToolCall, DurableWaitRequest]:
    """The first call: it requests a durable wait."""

    tool_call = ToolCall("tooluse-setup", "set_up_tools")
    waiting = call(agent, tool_ids, tool_call, **kwargs)
    assert waiting["status"] == "waiting", waiting
    assert len(tool_call.waits) == 1
    return tool_call, tool_call.waits[0]


def resumed_outcome(agent, task_id: str = "task-lead") -> dict:
    """Assert the task resumed onto a fresh turn and return the outcome JSON carried in its resume note."""

    manager = agent.task_manager
    assert get_human_interaction_blocker(manager, task_id) is None
    assert manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    directive = manager.read_runtime_resume_directive(task_id)
    assert directive is not None and tool_setup_run_runtime.RUN_ENDED_NOTE in directive
    raw = directive.split(tool_setup_run_runtime.RUN_ENDED_NOTE, 1)[1]
    return json.loads(raw)


def store(agent):
    return access_runtime.runtime_access(agent).service.store


@pytest.mark.asyncio
async def test_repos_in_github_with_access_and_sign_in_missing(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    tool_call, wait_req = start(lead, [GITHUB], purpose="list the repos you can access in GitHub")

    [reason] = tool_call.reasons
    assert reason["kind"] == TOOL_SETUP_RUN_KIND
    [request] = store(lead).list_requests(TEAM)
    assert request.status is AccessRequestStatus.WAITING and request.target.id == GITHUB
    run = the_run(lead)
    assert run.workflow_id, "two pieces: one workflow page"
    record = workflow_service_for(lead).repository.get(run.workflow_id)
    assert [step.step_id for step in record.steps] == ["access_github", "sign_in_github", "do_the_work"]
    assert record.step("access_github").request_ids == (request.request_id,)

    await pause_turn(lead, wait_req)
    [page] = sent_pages(lead)
    assert (page.tool_id, page.kind) == (GITHUB, "sign_in")
    assert "list the repos you can access in GitHub" in page.reason
    assert get_human_interaction_blocker(lead.task_manager, "task-lead")["kind"] == TOOL_SETUP_RUN_KIND
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.WAITING

    await decide(lead, request.request_id, AccessReviewChoice.APPROVE)
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.WAITING, "the sign-in still waits"
    await gateway_result(lead, page, "completed", account_label="exampleuser")

    result = resumed_outcome(lead)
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
    """TeamLead's model, scripted: calls set_up_tools on turn 1, answers from the resume note on turn 2."""

    def __init__(self) -> None:
        self.config: dict = {}
        self.outcomes: list[dict] = []

    def update_config(self, **model_config) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict:
        return self.config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):  # pragma: no cover
        raise NotImplementedError
        yield {}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        texts = [
            block["text"]
            for message in messages
            for block in message.get("content", [])
            if isinstance(block, dict) and "text" in block
        ]
        joined = "\n".join(texts)
        yield {"messageStart": {"role": "assistant"}}
        if tool_setup_run_runtime.RUN_ENDED_NOTE not in joined:
            call = {"tool_ids": [GITHUB], "purpose": "see which repositories you can access in GitHub"}
            yield {"contentBlockStart": {"start": {"toolUse": {"name": "set_up_tools", "toolUseId": "call-setup"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(call)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        outcome = json.loads(joined.split(tool_setup_run_runtime.RUN_ENDED_NOTE, 1)[1])
        self.outcomes.append(outcome)
        github = outcome["tools"][0]
        answer = f"{' '.join(github['what_happened'])} Checking your repositories now."
        yield {"contentBlockDelta": {"delta": {"text": answer}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.mark.asyncio
async def test_the_github_example_end_to_end_with_a_scripted_team_lead(tmp_path: Path, monkeypatch) -> None:
    """"What repos can you access in GitHub?" with access and the sign-in both missing."""

    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    model = _ScriptedTeamLead()
    team_lead = Agent(model=model, tools=[set_up_tools], hooks=[DurableWaitStopHook()], callback_handler=None)
    set_agent_ref(lead)

    def _run_first_turn():
        with task_work("task-lead", can_pause=True):
            result = team_lead("What repos can you access in GitHub?")
            return result, pending_durable_wait()

    paused, wait_req = await asyncio.to_thread(_run_first_turn)

    assert paused.stop_reason == "end_turn" and wait_req is not None
    assert wait_req.kind == TOOL_SETUP_RUN_KIND
    await pause_turn(lead, wait_req)
    [request] = store(lead).list_requests(TEAM)
    [page] = sent_pages(lead)
    await decide(lead, request.request_id, AccessReviewChoice.APPROVE)
    await gateway_result(lead, page, "completed", account_label="exampleuser")
    directive = lead.task_manager.read_runtime_resume_directive("task-lead")
    assert directive is not None

    fresh_team_lead = Agent(model=model, tools=[set_up_tools], hooks=[DurableWaitStopHook()], callback_handler=None)
    resumed = await asyncio.to_thread(fresh_team_lead, directive)

    [outcome] = model.outcomes
    assert outcome["status"] == "ready" and outcome["workflow_url"].startswith("/workflows/")
    assert str(resumed).strip() == (
        "TeamLead may use GitHub. Signed in to GitHub as exampleuser. Checking your repositories now."
    )
    assert len(store(lead).list_requests(TEAM)) == 1 and len(sent_pages(lead)) == 1, "nothing was asked twice"


@pytest.mark.asyncio
async def test_work_a_worker_does_asks_once_for_access_the_team_lead_may_hand_on(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: {"sign_in": {"state": "signed_in", "account": "exampleuser"}}})

    _tool_call, wait_req = start(lead, [GITHUB], agent_type="WebResearchAgent", purpose="triage the GitHub issues")

    # Workers keep no access: one request, for TeamLead, which it may hand on to the worker's tasks.
    run = the_run(lead)
    assert [piece.kind for piece in run.pieces] == ["access"] and run.workflow_id is None
    [request] = store(lead).list_requests(TEAM)
    assert request.subject.id == f"{TEAM}/TeamArchitect" and request.hand_on is True
    await pause_turn(lead, wait_req)
    await decide(lead, request.request_id, AccessReviewChoice.APPROVE)

    [grant] = [store(lead).get(grant_id) for grant_id in store(lead).get_request(request.request_id).grant_ids]
    assert grant.delegation_depth == 1, "the card's hand-on box starts ticked"
    result = resumed_outcome(lead)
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
    _tool_call, wait_req = start(lead, [GITHUB])
    await pause_turn(lead, wait_req)

    for attempt in (1, 2, 3):
        pages = sent_pages(lead)
        assert len(pages) == attempt, "trusted code offers a fresh page by itself"
        await gateway_result(lead, pages[-1], "expired", attempt=attempt)

    assert len(sent_pages(lead)) == 3, "no fourth page"
    result = resumed_outcome(lead)
    assert result["status"] == "not_ready"
    [line] = result["tools"][0]["what_happened"]
    assert "/link cli:github" in line and "Tell the person plainly" in result["next_step"]


@pytest.mark.asyncio
async def test_a_closed_page_stops_the_setup_and_is_not_asked_again(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, "cli:google": SIGNED_OUT | {"team_sign_in_app": "configured"}})
    _tool_call, wait_req = start(lead, [GITHUB, "cli:google"], purpose="check your GitHub and Gmail for Acme")
    await pause_turn(lead, wait_req)
    github, google = sent_pages(lead)

    await gateway_result(lead, github, "declined")

    result = resumed_outcome(lead)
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
    _tool_call, wait_req = start(lead, ["http:gitea"], purpose="list the Gitea repos")

    run = the_run(lead)
    assert [(piece.kind, piece.step_id) for piece in run.pieces] == [("external_step", "create_token"), ("account_link", None)]
    record = workflow_service_for(lead).repository.get(run.workflow_id)
    assert [step.step_id for step in record.steps] == ["gitea_create_token", "account_link_gitea", "do_the_work"]
    assert record.step("account_link_gitea").depends_on == ("gitea_create_token",)
    await pause_turn(lead, wait_req)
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
    result = resumed_outcome(lead)
    assert result["status"] == "ready"
    assert result["tools"][0]["what_happened"] == ["Gitea: Create a Gitea token: done.", "Link your account to Gitea: done."]


@pytest.mark.asyncio
async def test_prerequisite_tools_are_set_up_first(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "instance"
    write_instance_tool(root, _gitea(steps=False))
    write_instance_tool(root, _gitea("http:gitea-ci", prerequisites=("http:gitea",), steps=False))
    lead = lead_agent(tmp_path, enabled=False, instance_root=root)
    broker_states(monkeypatch, {"http:gitea": UNLINKED, "http:gitea-ci": UNLINKED})

    _call, wait_req = start(lead, ["http:gitea-ci"])

    assert the_run(lead).tool_ids == ("http:gitea", "http:gitea-ci"), "the prerequisite joins, first"
    await pause_turn(lead, wait_req)
    [first] = sent_pages(lead)
    assert first.tool_id == "http:gitea"
    await gateway_result(lead, first, "completed")
    assert [page.tool_id for page in sent_pages(lead)] == ["http:gitea", "http:gitea-ci"]


@pytest.mark.asyncio
async def test_after_an_agent_restart_the_task_resumes_from_a_directive(tmp_path: Path, monkeypatch) -> None:
    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _call, wait_req = start(lead, [GITHUB])
    await pause_turn(lead, wait_req)
    [page] = sent_pages(lead)

    await gateway_result(lead, page, "completed", account_label="exampleuser")

    manager = lead.task_manager
    assert get_human_interaction_blocker(manager, "task-lead") is None
    assert manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    directive = manager.read_runtime_resume_directive("task-lead")
    assert "Signed in to GitHub as exampleuser" in directive and '"status": "ready"' in directive
    await asyncio.wait_for(lead._pending_work_task, 2)  # the retained drain runs the task
    lead._continue_pending_work.assert_awaited()


def _restarted(lead, tmp_path: Path) -> SimpleNamespace:
    """The same agent after a restart: its saved work in a new TaskManager, no paused turn or held answer."""

    manager = TaskManager(db_path=str(tmp_path / "manager.db"))
    manager.set_owner_identity(lead.id, lead.name, TEAM, lead.named_agent_type)
    state = {key: value for key, value in vars(lead).items() if not key.startswith("_tool_setup_run")}
    return SimpleNamespace(
        **{
            **state,
            "task_manager": manager,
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
async def test_a_restart_after_a_lost_resume_recovers_the_task_with_the_result(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """The run ended on disk before the process stopped without resuming the task.

    Restart recovery keeps the task waiting because of its record, then the
    setup-run recovery resumes it from a note with the run's result, once,
    without waking the drain before startup ends.
    """
    lead = lead_agent(tmp_path, enabled=False, instance_root=tmp_path)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _call, wait_req = start(lead, [GITHUB])
    await pause_turn(lead, wait_req)
    [page] = sent_pages(lead)
    # Simulate a crash right after the run settled on disk, before _resume ran.
    monkeypatch.setattr(tool_setup_run_runtime, "_resume", AsyncMock(return_value=False))
    await gateway_result(lead, page, "completed", account_label="exampleuser")
    assert the_run(lead).status == "finished"
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.WAITING
    monkeypatch.undo()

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
    _tool_call, wait_req = start(lead, [GITHUB])
    await pause_turn(lead, wait_req)
    [request] = store(lead).list_requests(TEAM)

    await decide(lead, request.request_id, AccessReviewChoice.DENY)

    result = resumed_outcome(lead)
    assert result["status"] == "not_ready"
    assert "The person denied access to GitHub; do not ask again." in result["tools"][0]["what_happened"]
    record = workflow_service_for(lead).repository.get(the_run(lead).workflow_id)
    assert record.step("access_github").blocked_by_person


@pytest.mark.asyncio
async def test_c01_setup_run_settled_before_waiting_persists_resumes_immediately_in_start_run(
    tmp_path: Path, monkeypatch
) -> None:
    """C01: if the setup run's access request is decided before WAITING commits, pause_for_durable_wait still resumes."""
    lead = lead_agent(tmp_path)
    broker_states(monkeypatch, {GITHUB: {"sign_in": {"state": "signed_in", "account": "exampleuser"}}})
    _tool_call, wait_req = start(lead, [GITHUB], purpose="list repos")
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, "2026-09-25T00:00:00+00:00")
    [request] = store(lead).list_requests(TEAM)

    # Decision arrives while task is still IN_PROGRESS (before pause_for_durable_wait saves WAITING).
    await decide(lead, request.request_id, AccessReviewChoice.APPROVE)
    assert the_run(lead).status == "finished"

    # Now pause_for_durable_wait stages blocker, commits WAITING, flushes, and start_run sees settled run and resumes!
    await pause_turn(lead, wait_req)
    result = resumed_outcome(lead)
    assert result["status"] == "ready"
    assert result["tools"][0]["ready"] is True


@pytest.mark.asyncio
async def test_c11_set_up_tools_settles_then_fresh_turn_wait_pauses_and_resumes(
    tmp_path: Path, monkeypatch
) -> None:
    """C11: set_up_tools pauses durably -> settles -> fresh turn calls wait -> pauses durably & wakes when due."""
    from datetime import timedelta, timezone
    from custom_agents import timed_waits as timed_waits_rules

    base = datetime(2026, 9, 25, 10, 0, tzinfo=timezone.utc)
    now = [base]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now[0])

    lead = lead_agent(tmp_path, enabled=False)
    lead._wake_scheduler = lambda: None
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tool_call, setup_wait = start(lead, [GITHUB], purpose="list repos")
    await pause_turn(lead, setup_wait)
    [page] = sent_pages(lead)
    await gateway_result(lead, page, "completed", account_label="exampleuser")
    assert resumed_outcome(lead)["status"] == "ready"

    # Fresh resumed turn now calls wait(minutes=5, reason="Wait for repo sync").
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, base.isoformat())
    set_agent_ref(lead)
    with task_work("task-lead", can_pause=True):
        raw = await timed_waits.wait(
            minutes=5, reason="Wait for repo sync", tool_context=ToolCall("tu-wait-after-setup", "wait")
        )
        timer_wait = pending_durable_wait()
    assert json.loads(raw)["status"] == "waiting" and timer_wait is not None
    info = lead.task_manager.get_task_info("task-lead")
    await durable_wait_runtime.pause_for_durable_wait(
        lead, wait_request=timer_wait, task=info.task, msg_meta=info.meta
    )
    assert get_human_interaction_blocker(lead.task_manager, "task-lead")["kind"] == TIMED_WAIT_BLOCKER
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.WAITING

    now[0] = base + timedelta(minutes=6)
    assert await timed_wait_runtime.resume_due_timed_waits(lead) == 1
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(lead.task_manager, "task-lead") is None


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


@pytest.mark.asyncio
async def test_a_second_copy_of_a_page_result_is_ignored_even_after_the_task_ended(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """The gateway sends a kept result again when a team lead is back, so a copy can arrive twice (C02).

    The run applies each result once, before the check for an ended task, so a
    late copy never posts a second answer, a second history entry or a second
    workflow event; a result whose task had already ended is recorded too, so
    its copy is recognised as well.
    """

    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    from custom_agents import tool_setup_runtime

    lead = lead_agent(tmp_path, enabled=False)
    answers = AsyncMock()
    monkeypatch.setattr(tool_setup_runtime, "_publish_task_response", answers)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, "cli:google": SIGNED_OUT | {"team_sign_in_app": "configured"}})
    _tool_call, wait_req = start(lead, [GITHUB, "cli:google"], purpose="check your GitHub and Gmail for Acme")
    await pause_turn(lead, wait_req)
    github, google = sent_pages(lead)
    workflow_id = the_run(lead).workflow_id

    def workflow_events() -> int:
        return len(workflow_service_for(lead).repository.events(workflow_id, limit=500))

    def github_history() -> list[str]:
        entries = lead.task_manager.get_task_history_entries("task-lead", limit=None)
        return [entry.summary for entry in entries if entry.summary.startswith("Setup page (sign_in) for cli:github")]

    await gateway_result(lead, github, "completed", account_label="exampleuser")
    events_after_first = workflow_events()
    with caplog.at_level("INFO"):
        await gateway_result(lead, github, "completed", account_label="exampleuser")
    assert workflow_events() == events_after_first
    assert github_history() == ["Setup page (sign_in) for cli:github: completed."]
    assert the_run(lead).results_applied == (github.setup_request_id,)

    # The task ends while a result is still on its way, and copies keep arriving.
    lead.task_manager.complete_task("task-lead", datetime.now(timezone.utc).isoformat())
    with caplog.at_level("INFO"):
        await gateway_result(lead, github, "completed", account_label="exampleuser")
        await gateway_result(lead, google, "completed", account_label="me@acme.example")
        await gateway_result(lead, google, "completed", account_label="me@acme.example")

    assert answers.await_count == 1, "only the first copy of the result whose task had ended answers"
    assert github_history() == ["Setup page (sign_in) for cli:github: completed."]
    assert the_run(lead).results_applied == (github.setup_request_id, google.setup_request_id)
    duplicates = [record.getMessage() for record in caplog.records if "event=tool_setup_result_duplicate" in record.getMessage()]
    assert len(duplicates) == 3
    assert f"setup_request_id={google.setup_request_id} status=completed" in duplicates[-1]


@pytest.mark.asyncio
async def test_a_copy_of_an_expired_pages_result_is_recognised_after_the_page_was_offered_again(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """The piece carries the new page's id; the run's applied ids still recognise the old result's copy.

    Without them, a copy arriving after the task ended matched no run and
    posted the orphaned-result answer ("... was not finished") to the person.
    """

    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    from custom_agents import tool_setup_runtime

    lead = lead_agent(tmp_path, enabled=False)
    answers = AsyncMock()
    monkeypatch.setattr(tool_setup_runtime, "_publish_task_response", answers)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tool_call, wait_req = start(lead, [GITHUB])
    await pause_turn(lead, wait_req)
    [first] = sent_pages(lead)

    await gateway_result(lead, first, "expired", attempt=1)
    await gateway_result(lead, first, "expired", attempt=1)
    pages = sent_pages(lead)
    assert len(pages) == 2, "one fresh page, not two"
    [piece] = the_run(lead).pieces
    assert (piece.setup_request_id, piece.attempt) == (pages[-1].setup_request_id, 2)

    lead.task_manager.complete_task("task-lead", datetime.now(timezone.utc).isoformat())
    with caplog.at_level("INFO"):
        await gateway_result(lead, first, "expired", attempt=1)

    answers.assert_not_awaited()
    assert f"event=tool_setup_result_duplicate run_id={the_run(lead).run_id}" in caplog.text


@pytest.mark.asyncio
async def test_a_result_replayed_into_a_run_stored_by_the_previous_version_is_handled_as_before(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """A run saved by the previous version records no result ids (C10, finding F2).

    A copy replayed into it after the upgrade (an inbox message the stopped
    agent had not cleared) gets the previous version's handling: the done
    piece stays done, the follow-up steps run again so the task still
    continues, and only from then on is a further copy ignored.
    """

    from custom_agents.tool_setup_run_runtime import run_repository
    from storage.tool_setup_run_repository import RUN_TABLE

    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT, "cli:google": SIGNED_OUT | {"team_sign_in_app": "configured"}})
    _tool_call, wait_req = start(lead, [GITHUB, "cli:google"], purpose="check your GitHub and Gmail for Acme")
    await pause_turn(lead, wait_req)
    github, _google = sent_pages(lead)
    await gateway_result(lead, github, "completed", account_label="exampleuser")
    run = the_run(lead)
    # Store the run as the previous version wrote it: the same run without the result ids.
    stored = json.loads(run.model_dump_json())
    del stored["results_applied"], stored["results_handled"]
    repository = run_repository(lead)
    with repository._connect() as conn:
        conn.execute(
            f"UPDATE {RUN_TABLE} SET payload_json = {repository.dialect.bind} WHERE run_id = {repository.dialect.bind}",
            (json.dumps(stored), run.run_id),
        )
        conn.commit()
    assert (the_run(lead).results_applied, the_run(lead).results_handled) == ((), ()), "it loads"

    with caplog.at_level("INFO"):
        await gateway_result(lead, github, "completed", account_label="exampleuser")

    assert "event=tool_setup_result_duplicate" not in caplog.text, "the previous version's copy is handled as it was"
    assert [piece.status for piece in the_run(lead).pieces if piece.tool_id == GITHUB] == ["done"]
    assert _github_history(lead) == ["Setup page (sign_in) for cli:github: completed."] * 2
    assert the_run(lead).results_handled == (github.setup_request_id,)

    with caplog.at_level("INFO"):
        await gateway_result(lead, github, "completed", account_label="exampleuser")
    assert f"event=tool_setup_result_duplicate run_id={run.run_id}" in caplog.text
    assert len(_github_history(lead)) == 2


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
    _tool_call, wait_req = start(lead, [GITHUB, "cli:google"], purpose="check your GitHub and Gmail for Acme")
    await pause_turn(lead, wait_req)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_step", ["task_lookup", "workflow_step", "history", "next_pages"])
async def test_a_result_whose_first_handling_failed_continues_the_task_when_dispatched_again(
    tmp_path: Path, monkeypatch, caplog, failing_step: str
) -> None:
    """The run applied the result, then a follow-up step failed; the inbox dispatches it again and the task resumes."""

    from custom_agents import tool_setup_run_runtime as run_runtime

    lead, github = await _github_page_after_google(tmp_path, monkeypatch)
    error = RuntimeError("the store is unavailable for a moment")
    if failing_step == "task_lookup":
        monkeypatch.setattr(lead.task_manager, "get_task_info", _failing_once(lead.task_manager.get_task_info, error))
    elif failing_step == "workflow_step":
        monkeypatch.setattr(run_runtime, "record_setup_result", _failing_once(run_runtime.record_setup_result, error))
    elif failing_step == "history":
        monkeypatch.setattr(
            run_runtime, "append_wait_history", _async_failing_once(run_runtime.append_wait_history, error)
        )
    else:
        monkeypatch.setattr(run_runtime, "advance", _async_failing_once(run_runtime.advance, error))

    with pytest.raises(RuntimeError):
        await gateway_result(lead, github, "completed", account_label="exampleuser")
    assert the_run(lead).results_applied[-1] == github.setup_request_id
    assert github.setup_request_id not in the_run(lead).results_handled
    with caplog.at_level("INFO"):
        await gateway_result(lead, github, "completed", account_label="exampleuser")

    assert "event=tool_setup_result_handled_again" in caplog.text
    assert "event=tool_setup_result_duplicate" not in caplog.text
    assert resumed_outcome(lead)["status"] == "ready", "the task resumes"
    assert the_run(lead).status == "finished"
    assert _page_on_its_step(lead, github.setup_request_id)[1] == "completed", "its workflow step records the page"
    assert 1 <= len(_github_history(lead)) <= 2, "at most one repeated history entry"
    assert github.setup_request_id in the_run(lead).results_handled

    caplog.clear()
    with caplog.at_level("INFO"):
        await gateway_result(lead, github, "completed", account_label="exampleuser")
    assert "event=tool_setup_result_duplicate" in caplog.text, "once handled, a copy is ignored"


@pytest.mark.asyncio
async def test_an_answer_for_an_ended_task_that_failed_is_sent_when_dispatched_again_and_only_once(
    tmp_path: Path, monkeypatch
) -> None:
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    from custom_agents import tool_setup_runtime

    lead, github = await _github_page_after_google(tmp_path, monkeypatch)
    lead.task_manager.complete_task("task-lead", datetime.now(timezone.utc).isoformat())
    answers = AsyncMock(side_effect=[TimeoutError("nats: timeout"), None, None])
    monkeypatch.setattr(tool_setup_runtime, "_publish_task_response", answers)

    with pytest.raises(TimeoutError):
        await gateway_result(lead, github, "completed", account_label="exampleuser")
    await gateway_result(lead, github, "completed", account_label="exampleuser")
    await gateway_result(lead, github, "completed", account_label="exampleuser")

    assert answers.await_count == 2, "the failed answer is sent again; a later copy does not answer a third time"


@pytest.mark.asyncio
async def test_a_late_copy_of_an_expired_pages_result_leaves_the_completed_step_alone(tmp_path: Path, monkeypatch) -> None:
    lead, first = await _github_page_after_google(tmp_path, monkeypatch)
    await gateway_result(lead, first, "expired", attempt=1)
    second = sent_pages(lead)[-1]
    assert second.setup_request_id != first.setup_request_id
    await gateway_result(lead, second, "completed", account_label="exampleuser")
    step_before, pages_before = _page_on_its_step(lead, second.setup_request_id), len(sent_pages(lead))

    await gateway_result(lead, first, "expired", attempt=1)

    assert _page_on_its_step(lead, second.setup_request_id) == step_before
    assert len(sent_pages(lead)) == pages_before


@pytest.mark.asyncio
async def test_a_first_result_for_a_piece_whose_page_send_failed_is_not_a_duplicate(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """The page request raised (NATS may still have stored it), so the piece failed; the page opened anyway (F2)."""

    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    lead.team_comms.send_message.side_effect = TimeoutError("nats: timeout")
    _tool_call, wait_req = start(lead, [GITHUB], purpose="list the repos")
    await pause_turn(lead, wait_req)
    [page] = sent_pages(lead)
    lead.team_comms.send_message.side_effect = None

    with caplog.at_level("INFO"):
        await gateway_result(lead, page, "completed", account_label="exampleuser")

    assert "event=tool_setup_result_duplicate" not in caplog.text
    assert [piece.status for piece in the_run(lead).pieces] == ["failed"], "a stale result never changes the piece"
    assert _github_history(lead) == ["Setup page (sign_in) for cli:github: completed."]


@pytest.mark.asyncio
async def test_recovery_and_a_copy_of_a_result_whose_handling_failed_resume_the_task_once(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """Setup-run recovery advances the run before the copy arrives; the copy still finishes its steps, without a second resume."""

    from custom_agents import paused_wait_resume
    from custom_agents import tool_setup_run_runtime as run_runtime

    lead, github = await _github_page_after_google(tmp_path, monkeypatch)
    # The first handling stops at the task lookup: no workflow step, history entry or advance yet.
    monkeypatch.setattr(
        lead.task_manager, "get_task_info", _failing_once(lead.task_manager.get_task_info, RuntimeError("store busy"))
    )
    with pytest.raises(RuntimeError):
        await gateway_result(lead, github, "completed", account_label="exampleuser")
    assert the_run(lead).status == "waiting", "the result was saved, its advance lost"
    assert _page_on_its_step(lead, github.setup_request_id)[1] != "completed"
    wakes = []
    real_wake = paused_wait_resume.schedule_pending_work
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda agent: (wakes.append(1), real_wake(agent))[1])
    monkeypatch.setattr(run_runtime, "RECENT_RUN_SECONDS", -1.0)

    assert await run_runtime.resume_ended_setup_runs(lead) == 1
    assert resumed_outcome(lead)["status"] == "ready" and len(wakes) == 1, "recovery resumed the task"
    assert _page_on_its_step(lead, github.setup_request_id)[1] != "completed", "recovery does not record the page"

    with caplog.at_level("INFO"):
        await gateway_result(lead, github, "completed", account_label="exampleuser")

    assert "event=tool_setup_result_handled_again" in caplog.text
    assert len(wakes) == 1, "the copy does not resume the task again"
    assert _page_on_its_step(lead, github.setup_request_id)[1] == "completed"
    assert _github_history(lead) == ["Setup page (sign_in) for cli:github: completed."]
    assert github.setup_request_id in the_run(lead).results_handled


# -- C22 & C23: unpausable turns and wait-pair compatibility ----------------------------------


@pytest.mark.parametrize("enabled", [True, False], ids=["auth_on", "auth_off"])
def test_c23_set_up_tools_in_unpausable_turn_refuses_without_side_effects(
    tmp_path: Path, monkeypatch, enabled: bool
) -> None:
    """C23: in a non-pausable (question) turn, set_up_tools refuses before creating a run, workflow, or Inbox request."""

    from custom_agents.tool_setup_run_runtime import run_repository

    lead = lead_agent(tmp_path, enabled=enabled)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    set_agent_ref(lead)
    tool_call = ToolCall("tu-c23", "set_up_tools")
    with task_work("task-lead", can_pause=False):
        out = json.loads(set_up_tools._tool_func(tool_ids=[GITHUB], purpose="list repos", tool_context=tool_call))
        wait_req = pending_durable_wait()

    assert out["status"] == "refused"
    assert "cannot wait" in out["reason"].lower()
    assert "authorization is off" not in out["reason"].lower()
    assert wait_req is None
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    if enabled:
        assert store(lead).list_requests(TEAM) == []
    assert workflow_service_for(lead).repository.for_task(team_id=TEAM, task_id="task-lead") == []


def test_c23_set_up_tools_in_unpausable_turn_returns_ready_when_no_setup_needed(
    tmp_path: Path, monkeypatch
) -> None:
    """C23: read-only planning still runs in a non-pausable turn, so already-ready tools return ready."""

    lead = lead_agent(tmp_path, enabled=False)
    broker_states(monkeypatch, {GITHUB: {"sign_in": {"state": "signed_in", "account": "exampleuser"}}})
    set_agent_ref(lead)
    tool_call = ToolCall("tu-c23-ready", "set_up_tools")
    with task_work("task-lead", can_pause=False):
        out = json.loads(set_up_tools._tool_func(tool_ids=[GITHUB], tool_context=tool_call))
        wait_req = pending_durable_wait()

    assert out["status"] == "ready"
    assert wait_req is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("existing_kind", "existing_blocker"),
    [
        ("access_request", {"kind": "access_request", "access_request_id": "req-existing", "access_request_ids": ["req-existing"]}),
        (TOOL_SETUP_RUN_KIND, {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-existing"}),
    ],
    ids=["existing_access_request", "existing_setup_run"],
)
async def test_c22_set_up_tools_refuses_when_incompatible_wait_already_held(
    tmp_path: Path, monkeypatch, existing_kind: str, existing_blocker: dict
) -> None:
    """C22: while a task already holds an access or setup-run wait, set_up_tools refuses cleanly without side effects,
    and durable_wait_runtime raises if an incompatible pair ever reaches it directly."""

    from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker
    from custom_agents.tool_setup_run_runtime import run_repository

    lead = lead_agent(tmp_path, enabled=True)
    mgr = lead.task_manager
    mgr.get_next_task_to_process()
    mgr.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    record_human_interaction_blocker(mgr, "task-lead", existing_blocker)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    set_agent_ref(lead)
    tool_call = ToolCall("tu-c22", "set_up_tools")
    with task_work("task-lead", existing_wait_kind=existing_kind):
        out = json.loads(set_up_tools._tool_func(tool_ids=[GITHUB], purpose="list repos", tool_context=tool_call))
        wait_req = pending_durable_wait()

    assert out["status"] == "refused"
    assert wait_req is None
    assert run_repository(lead).for_task(team_id=TEAM, task_id="task-lead") == []
    assert store(lead).list_requests(TEAM) == []
    assert workflow_service_for(lead).repository.for_task(team_id=TEAM, task_id="task-lead") == []
    assert get_human_interaction_blocker(mgr, "task-lead") == existing_blocker

    # Defense-in-depth: direct runtime call with the incompatible pair raises RuntimeError.
    info = mgr.get_task_info("task-lead")
    with pytest.raises(RuntimeError, match="cannot start"):
        await durable_wait_runtime.pause_for_durable_wait(
            lead,
            wait_request=DurableWaitRequest(
                kind=TOOL_SETUP_RUN_KIND,
                wait_id="run-impossible",
                reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-impossible"},
                tool_name="set_up_tools",
            ),
            task=info.task,
            msg_meta=info.meta,
        )
    assert get_human_interaction_blocker(mgr, "task-lead") == existing_blocker


@pytest.mark.asyncio
async def test_c22_setup_run_and_timed_wait_pairs_behave_cleanly(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """C22: a timer yields to an existing setup run (0 minutes charged), and a setup run replaces an existing timer."""

    from datetime import timezone
    from custom_agents.task_human_interaction_blockers import record_human_interaction_blocker
    from custom_agents.timed_waits import WaitLedger, timed_wait_record

    # 1. Existing tool_setup_run + new timed_wait -> timer yields, setup run stays, 0 minutes charged.
    lead1 = lead_agent(tmp_path / "case1", enabled=False)
    mgr1 = lead1.task_manager
    mgr1.get_next_task_to_process()
    now_iso = datetime.now(timezone.utc).isoformat()
    mgr1.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, now_iso)
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tc1, wait_setup1 = start(lead1, [GITHUB])
    await pause_turn(lead1, wait_setup1)
    run_id_1 = the_run(lead1).run_id
    # Simulate a wake-up turn running while the setup run still waits.
    mgr1.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, now_iso)

    set_agent_ref(lead1)
    with task_work("task-lead", existing_wait_kind=TOOL_SETUP_RUN_KIND):
        out_tw = json.loads(await timed_waits.wait._tool_func(minutes=5, reason="Wait for CI", tool_context=ToolCall("tu-tw", "wait")))
        wait_tw = pending_durable_wait()
    assert out_tw["status"] == "waiting" and wait_tw is not None
    info1 = mgr1.get_task_info("task-lead")
    with caplog.at_level(logging.INFO):
        await durable_wait_runtime.pause_for_durable_wait(
            lead1, wait_request=wait_tw, task=info1.task, msg_meta=info1.meta
        )
    assert "event=timed_wait_deferred" in caplog.text and "active_kind=tool_setup_run" in caplog.text
    blocker1 = get_human_interaction_blocker(mgr1, "task-lead")
    assert blocker1 is not None and blocker1["kind"] == TOOL_SETUP_RUN_KIND and blocker1["run_id"] == run_id_1
    assert mgr1.get_task_info("task-lead").state == ProgressState.WAITING
    assert WaitLedger.from_history(mgr1.get_task_info("task-lead")).total_minutes == 0

    # 2. Existing timed_wait + new tool_setup_run -> setup run replaces timer cleanly.
    caplog.clear()
    lead2 = lead_agent(tmp_path / "case2", enabled=False)
    mgr2 = lead2.task_manager
    mgr2.get_next_task_to_process()
    mgr2.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, now_iso)
    record_human_interaction_blocker(
        mgr2,
        "task-lead",
        timed_wait_record(
            wait_id="tw-old",
            tool="wait",
            tool_use_id="tu-old",
            minutes=30,
            reason="Wait for build",
            requested_at=now_iso,
            resume_at=now_iso,
        ),
    )
    set_agent_ref(lead2)
    with task_work("task-lead", existing_wait_kind=TIMED_WAIT_BLOCKER):
        out_s2 = json.loads(set_up_tools._tool_func(tool_ids=[GITHUB], tool_context=ToolCall("tu-s2", "set_up_tools")))
        wait_s2 = pending_durable_wait()
    assert out_s2["status"] == "waiting" and wait_s2 is not None
    with caplog.at_level(logging.INFO):
        await pause_turn(lead2, wait_s2)
    assert (
        "event=durable_wait_existing_blocker_replaced" in caplog.text
        and "previous_kind=timed_wait new_kind=tool_setup_run" in caplog.text
    )
    blocker2 = get_human_interaction_blocker(mgr2, "task-lead")
    assert blocker2 is not None and blocker2["kind"] == TOOL_SETUP_RUN_KIND
    assert mgr2.get_task_info("task-lead").state == ProgressState.WAITING


@pytest.mark.asyncio
async def test_c22_llm_turn_executor_populates_existing_wait_kind_from_task_blocker() -> None:
    """C22: LLMTurnExecutor._prepare_invocation reads the task's current blocker kind onto TaskWork."""

    from collections import deque
    from custom_agents.structured_llm_messages import (
        StructuredAgentTurnDecision,
        StructuredTaskPayload,
        TaskResponseAction,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_tools.runtime_context import current_task_work
    from tests.test_runtime_owner_boundaries import build_turn_owner

    observed: list[str | None] = []
    decision = StructuredAgentTurnDecision(
        actions=[TaskResponseAction(task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer="done"))]
    )

    async def invoke(prompt, **kwargs):
        work = current_task_work()
        observed.append(work.existing_wait_kind if work is not None else None)
        return SimpleNamespace(stop_reason="end_turn", structured_output=decision)

    executor, _ = build_turn_owner(
        invoke=invoke,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        task_operations={
            "get_human_interaction_blocker": lambda _task_id: {"kind": TOOL_SETUP_RUN_KIND, "run_id": "run-xyz"},
        },
    )
    task = Task(task_id="task-c22-exec", task_type=MessageMetaType.REQUEST, problem_statement="Continue")
    with task_work(task.task_id):
        await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())

    assert observed == [TOOL_SETUP_RUN_KIND]


@pytest.mark.asyncio
async def test_a1_set_up_tools_crash_window_reuses_matching_run_and_access_request(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """A1: crash after set_up_tools submits access request and before blocker save reuses the run and card."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import PIECE_ACCESS, RUN_WAITING

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    # First call: creates run, workflow, and WAITING access request; simulates crash before pause_turn saves blocker.
    _tc1, _wait1 = start(lead, [GITHUB], purpose="list your GitHub repositories")
    assert get_human_interaction_blocker(lead.task_manager, "task-lead") is None
    run1 = the_run(lead)
    [req1] = store(lead).list_requests(TEAM)
    assert req1.status is AccessRequestStatus.WAITING
    assert run1.workflow_id is not None

    # Simulate restart on a new lead agent_id and retry with the same tool/level (reworded purpose).
    lead.id = "agent-TeamArchitect-restarted"
    with caplog.at_level(logging.INFO, logger="custom_tools.providers.tool_setup"):
        _tc2, wait2 = start(lead, [GITHUB], purpose="check your GitHub repos after restart")

    assert "event=tool_setup_run_reused" in caplog.text
    runs = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    assert [r.run_id for r in runs] == [run1.run_id]
    assert runs[0].agent_id == "agent-TeamArchitect-restarted"
    assert runs[0].workflow_id == run1.workflow_id
    assert wait2.wait_id == run1.run_id

    all_reqs = store(lead).list_requests(TEAM)
    assert [r.request_id for r in all_reqs] == [req1.request_id]
    assert all_reqs[0].requester_agent_id == "agent-TeamArchitect-restarted"

    # Also cover crash after AccessRequests.submit before repository.save attached request_id to the piece.
    detached_pieces = tuple(
        p.model_copy(update={"request_id": None, "status": "pending"}) if p.kind == PIECE_ACCESS else p
        for p in runs[0].pieces
    )
    run_repository(lead).save(runs[0].model_copy(update={"pieces": detached_pieces, "status": RUN_WAITING}))
    _tc3, wait3 = start(lead, [GITHUB], purpose="retry when piece request_id was not saved yet")
    assert wait3.wait_id == run1.run_id
    assert [r.request_id for r in store(lead).list_requests(TEAM)] == [req1.request_id]

    # Pause on the reused wait, approve the single card, and complete sign-in: task resumes cleanly.
    await pause_turn(lead, wait3)
    await decide(lead, req1.request_id, AccessReviewChoice.APPROVE)
    [sign_in_page] = sent_pages(lead)
    await gateway_result(lead, sign_in_page, "completed", account_label="octocat")
    outcome = resumed_outcome(lead)
    assert outcome["status"] == "ready"
    assert outcome["tools"][0]["tool_id"] == GITHUB


@pytest.mark.asyncio
async def test_a1_c04_set_up_tools_mismatched_retry_supersedes_run_and_closes_workflow_steps(
    tmp_path: Path, monkeypatch
) -> None:
    """A1 + C04: a mismatched retry after crash reuses shared cards, supersedes run A, and leaves no open access steps."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import (
        PIECE_ACCESS,
        RUN_STOPPED,
        RUN_WAITING,
        STOP_REASON_SUPERSEDED,
        WORK_STEP_ID,
    )
    from custom_messages.contracts.access_workflow_v2 import CLOSED_STEP_STATES, WorkflowStepState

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

    # First call asks for GitHub + Google (2 access pieces -> publishes a workflow with 2 access steps + do_the_work).
    # Crash before pause_turn saves the blocker.
    _tc1, _wait1 = start(lead, [GITHUB, "cli:google"], purpose="check GitHub and Gmail")
    run_a = the_run(lead)
    assert run_a.workflow_id is not None
    reqs_a = {r.target.id: r for r in store(lead).list_requests(TEAM)}
    assert set(reqs_a) == {GITHUB, "cli:google"}
    gh_req_id = reqs_a[GITHUB].request_id
    google_req_id = reqs_a["cli:google"].request_id

    # Mismatched retry asks ONLY for GitHub (at the same read level) on a restarted agent_id.
    lead.id = "agent-TeamArchitect-restarted"
    _tc2, wait_b = start(lead, [GITHUB], purpose="check GitHub only")
    runs = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    assert len(runs) == 2
    refreshed_a = next(r for r in runs if r.run_id == run_a.run_id)
    run_b = next(r for r in runs if r.run_id != run_a.run_id)
    assert refreshed_a.status == RUN_STOPPED and refreshed_a.stop_reason == STOP_REASON_SUPERSEDED
    assert run_b.status == RUN_WAITING and wait_b.wait_id == run_b.run_id
    assert run_b.workflow_id == run_a.workflow_id

    # Exactly one Inbox card for GitHub (reused!); the dropped Google request was withdrawn cleanly.
    all_reqs = store(lead).list_requests(TEAM)
    assert [r.request_id for r in all_reqs if r.target.id == GITHUB] == [gh_req_id]
    assert store(lead).get_request(gh_req_id).status is AccessRequestStatus.WAITING
    assert store(lead).get_request(google_req_id).status is AccessRequestStatus.WITHDRAWN

    # The dropped Google workflow step is already closed as OMITTED (superseded); GitHub's step transferred onto run_b.
    wf_service = workflow_service_for(lead)
    wf_before = wf_service.repository.get(run_a.workflow_id)
    assert wf_before is not None
    assert wf_before.step("access_google").state is WorkflowStepState.OMITTED
    assert wf_before.step("access_google").superseded is True
    gh_piece_b = next(p for p in run_b.pieces if p.kind == PIECE_ACCESS and p.tool_id == GITHUB)
    assert gh_piece_b.workflow_step_id == "access_github"

    # Pause on run_b and approve the single GitHub card: on_access_decided routes to run_b (not superseded run_a),
    # resumes the task, completes access_github, and leaves zero incomplete dependencies on do_the_work.
    await pause_turn(lead, wait_b)
    await decide(lead, gh_req_id, AccessReviewChoice.APPROVE)

    outcome = resumed_outcome(lead)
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

    from custom_agents.task_human_interaction_blockers import ACCESS_REQUEST_BLOCKER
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

    # First turn: set_up_tools creates WAITING run A and request R1, then crashes before saving the blocker.
    _tc1, _wait1 = start(lead, [GITHUB], purpose="list your GitHub repositories")
    assert get_human_interaction_blocker(lead.task_manager, "task-lead") is None
    [req1] = store(lead).list_requests(TEAM)
    assert req1.status is AccessRequestStatus.WAITING

    # Retried turn calls request_access instead of set_up_tools, reuses R1, and pauses on ACCESS_REQUEST_BLOCKER.
    lead.id = "agent-TeamArchitect-restarted"
    tc_req = ToolCall("tu-c06-a", "request_access")
    result = run_tool(
        lead, request_access, "read", "Need GitHub read access", tc_req, tool_id=GITHUB
    )
    assert result["status"] == "waiting", result
    assert result["request_id"] == req1.request_id
    assert len(store(lead).list_requests(TEAM)) == 1
    [wait_req] = tc_req.waits
    await pause_turn(lead, wait_req)
    blocker = get_human_interaction_blocker(lead.task_manager, "task-lead")
    assert blocker is not None and blocker["kind"] == ACCESS_REQUEST_BLOCKER
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.WAITING

    # Approving R1 must resume the task IMMEDIATELY inside handle_access_request_resolved (no recovery pass).
    await decide(lead, req1.request_id, AccessReviewChoice.APPROVE)
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(lead.task_manager, "task-lead") is None


@pytest.mark.asyncio
async def test_c06_reused_request_from_stopped_setup_run_resumes_immediately_via_request_access(
    tmp_path: Path, monkeypatch
) -> None:
    """C06(b): request_access reusing a still-WAITING request from a stopped setup run resumes immediately on notice."""

    from custom_agents.task_human_interaction_blockers import ACCESS_REQUEST_BLOCKER
    from custom_agents.tool_setup_runs import RUN_STOPPED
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

    # Setup run for two tools pauses on SETUP_RUN_BLOCKER; person denies GitHub, stopping the run while Google waits.
    _tc1, wait1 = start(lead, [GITHUB, "cli:google"], purpose="check GitHub and Google")
    reqs = {r.target.id: r for r in store(lead).list_requests(TEAM)}
    await pause_turn(lead, wait1)
    await decide(lead, reqs[GITHUB].request_id, AccessReviewChoice.DENY)
    assert the_run(lead).status == RUN_STOPPED
    assert store(lead).get_request(reqs["cli:google"].request_id).status is AccessRequestStatus.WAITING
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.ACCEPTED

    # Resumed turn begins executing and calls request_access for Google, reusing its WAITING request R2.
    lead.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    tc_req = ToolCall("tu-c06-b", "request_access")
    result = run_tool(
        lead, request_access, "read", "Need Google read", tc_req, tool_id="cli:google"
    )
    assert result["status"] == "waiting", result
    assert result["request_id"] == reqs["cli:google"].request_id
    assert len(store(lead).list_requests(TEAM)) == 2
    [wait_req] = tc_req.waits
    await pause_turn(lead, wait_req)
    blocker = get_human_interaction_blocker(lead.task_manager, "task-lead")
    assert blocker is not None and blocker["kind"] == ACCESS_REQUEST_BLOCKER

    # Approving R2 must resume the task IMMEDIATELY inside handle_access_request_resolved (no recovery pass).
    await decide(lead, reqs["cli:google"].request_id, AccessReviewChoice.APPROVE)
    assert lead.task_manager.get_task_info("task-lead").state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(lead.task_manager, "task-lead") is None


@pytest.mark.asyncio
async def test_c10_crash_mid_supersede_is_idempotent_and_preserves_active_steps(
    tmp_path: Path, monkeypatch
) -> None:
    """C10: a crash during _supersede_orphaned_runs leaves the orphan WAITING and a retry finishes cleanly."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import (
        PIECE_ACCESS,
        RUN_STOPPED,
        RUN_WAITING,
        STOP_REASON_SUPERSEDED,
        WORK_STEP_ID,
    )
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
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

    # First call: creates run A (GitHub + Google) with workflow, then crashes before blocker save.
    _tc1, _wait1 = start(lead, [GITHUB, "cli:google"], purpose="check GitHub and Google")
    run_a = the_run(lead)
    reqs_a = {r.target.id: r for r in store(lead).list_requests(TEAM)}
    gh_req_id = reqs_a[GITHUB].request_id
    google_req_id = reqs_a["cli:google"].request_id

    # Second call (mismatched retry for GitHub only) crashes AFTER saving run B with moved step links,
    # right when omitting run A's leftover workflow step.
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

    # Verify post-crash state: run B is saved with moved link, run A is STILL WAITING so the next retry finishes it.
    runs_mid = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    assert len(runs_mid) == 2
    mid_a = next(r for r in runs_mid if r.run_id == run_a.run_id)
    mid_b = next(r for r in runs_mid if r.run_id != run_a.run_id)
    assert mid_a.status == RUN_WAITING
    assert mid_b.status == RUN_WAITING
    assert next(p for p in mid_b.pieces if p.kind == PIECE_ACCESS).workflow_step_id == "access_github"

    # Third call (retry after the second crash): reuses run B, preserves access_github, omits access_google,
    # withdraws Google's request, and marks run A stopped.
    _tc3, wait_b = start(lead, [GITHUB], purpose="check GitHub only after second crash")
    assert wait_b.wait_id == mid_b.run_id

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

    # Approving GitHub resumes the task and unblocks do_the_work cleanly.
    await pause_turn(lead, wait_b)
    await decide(lead, gh_req_id, AccessReviewChoice.APPROVE)
    assert resumed_outcome(lead)["status"] == "ready"
    wf_done = wf_service.repository.get(run_a.workflow_id)
    assert wf_done is not None and wf_done.incomplete_dependencies(wf_done.step(WORK_STEP_ID)) == []


@pytest.mark.asyncio
async def test_c12_superseded_step_close_retries_conflict_and_defers_orphan_stop_on_persistent_error(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """C12: transient WorkflowConflict retries and closes leftover steps; persistent error leaves orphan WAITING."""

    from custom_agents.access_workflows import AccessWorkflowService
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import (
        RUN_STOPPED,
        RUN_WAITING,
        STOP_REASON_SUPERSEDED,
        WORK_STEP_ID,
    )
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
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
    _tc1, _wait1 = start(lead_retry, [GITHUB, "cli:google"], purpose="check GitHub and Google")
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
    _tc2, wait_b = start(lead_retry, [GITHUB], purpose="check GitHub only")
    assert conflicts_raised == 1

    wf_retry = workflow_service_for(lead_retry).repository.get(run_a.workflow_id)
    assert wf_retry is not None
    assert wf_retry.step("access_google").state is WorkflowStepState.OMITTED
    assert wf_retry.step("access_google").superseded is True
    assert store(lead_retry).get_request(google_req_id).status is AccessRequestStatus.WITHDRAWN
    runs_retry = run_repository(lead_retry).for_task(team_id=TEAM, task_id="task-lead")
    assert next(r for r in runs_retry if r.run_id == run_a.run_id).status == RUN_STOPPED

    await pause_turn(lead_retry, wait_b)
    await decide(lead_retry, gh_req_id, AccessReviewChoice.APPROVE)
    assert resumed_outcome(lead_retry)["status"] == "ready"
    wf_retry_done = workflow_service_for(lead_retry).repository.get(run_a.workflow_id)
    assert wf_retry_done is not None and wf_retry_done.incomplete_dependencies(wf_retry_done.step(WORK_STEP_ID)) == []

    # Part 2: persistent failure while closing a leftover step leaves the orphan WAITING and keeps its request
    # un-withdrawn so a subsequent retry finishes cleanup cleanly.
    lead_defer = lead_agent(tmp_path / "defer")
    lead_defer.task_manager.get_next_task_to_process()
    lead_defer.task_manager.update_main_task_state(
        "task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat()
    )
    _tc3, _wait3 = start(lead_defer, [GITHUB, "cli:google"], purpose="check GitHub and Google")
    run_c = the_run(lead_defer)
    reqs_c = {r.target.id: r for r in store(lead_defer).list_requests(TEAM)}
    google_req_c = reqs_c["cli:google"].request_id

    def _always_fail(self, record, step_id, *, summary, code):
        raise RuntimeError("transient workflow store outage")

    monkeypatch.setattr(AccessWorkflowService, "supersede_step", _always_fail)
    with caplog.at_level(logging.WARNING):
        _tc4, wait_d = start(lead_defer, [GITHUB], purpose="check GitHub only while store fails")
    assert "event=tool_setup_run_supersede_deferred" in caplog.text

    runs_deferred = run_repository(lead_defer).for_task(team_id=TEAM, task_id="task-lead")
    orphan_mid = next(r for r in runs_deferred if r.run_id == run_c.run_id)
    assert orphan_mid.status == RUN_WAITING
    assert store(lead_defer).get_request(google_req_c).status is AccessRequestStatus.WAITING
    wf_mid = workflow_service_for(lead_defer).repository.get(run_c.workflow_id)
    assert wf_mid is not None and wf_mid.step("access_google").state is WorkflowStepState.WAITING

    # Once the store recovers, a retried call reuses run D and finishes closing run C cleanly.
    monkeypatch.setattr(AccessWorkflowService, "supersede_step", orig_supersede)
    _tc5, wait_d2 = start(lead_defer, [GITHUB], purpose="check GitHub only after store recovers")
    assert wait_d2.wait_id == wait_d.wait_id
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
    """F1: crash between workflow submit and run save restores step links on same-tool retry and supersedes on diff retry."""

    from custom_agents.access_workflows import workflow_service_for
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import PIECE_ACCESS, WORK_STEP_ID
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from storage.tool_setup_run_repository import ToolSetupRunRepository

    # Case 1a: crash right after service.submit() (before trusted_progress and before repository.save).
    lead_a = lead_agent(tmp_path / "case1a")
    lead_a.task_manager.get_next_task_to_process()
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    wf_service_a = workflow_service_for(lead_a)
    orig_submit_a = wf_service_a.submit

    def _crash_after_submit(*args, **kwargs):
        orig_submit_a(*args, **kwargs)
        raise RuntimeError("simulated crash after workflow submit")

    monkeypatch.setattr(wf_service_a, "submit", _crash_after_submit)
    crashed_tc = ToolCall("tu-f1a-1", "set_up_tools")
    crashed_res = run_tool(lead_a, set_up_tools, [GITHUB], crashed_tc, purpose="check github")
    assert crashed_res["status"] == "refused"
    monkeypatch.setattr(wf_service_a, "submit", orig_submit_a)

    [run_a0] = run_repository(lead_a).for_task(team_id=TEAM, task_id="task-lead")
    assert run_a0.workflow_id is None
    assert all(p.workflow_step_id is None for p in run_a0.pieces)

    lead_a.id = "agent-TeamArchitect-restarted-1a"
    _tc_a2, wait_a2 = start(lead_a, [GITHUB], purpose="check github")
    run_a = the_run(lead_a)
    assert run_a.run_id == run_a0.run_id
    assert run_a.workflow_id is not None
    assert all(p.workflow_step_id is not None for p in run_a.pieces)
    await pause_turn(lead_a, wait_a2)
    req_a = next(p.request_id for p in run_a.pieces if p.kind == PIECE_ACCESS)
    await decide(lead_a, req_a, AccessReviewChoice.APPROVE)
    for page in sent_pages(lead_a):
        await gateway_result(lead_a, page, "completed", account_label="octocat")
    wf_a_after = wf_service_a.repository.get(run_a.workflow_id)
    assert wf_a_after is not None
    assert wf_a_after.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_a_after.step("sign_in_github").state is WorkflowStepState.COMPLETE
    assert wf_a_after.incomplete_dependencies(wf_a_after.step(WORK_STEP_ID)) == []

    # Case 1b: crash right after trusted_progress and right before repository.save(workflow_id).
    lead_b = lead_agent(tmp_path / "case1b")
    lead_b.task_manager.get_next_task_to_process()
    lead_b.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {"sign_in": {"state": "signed_in", "account": "me@example.test"}, "team_sign_in_app": "configured"},
        },
    )
    orig_save = ToolSetupRunRepository.save
    save_calls = {"n": 0}

    def _crash_first_save(self, run):
        save_calls["n"] += 1
        if save_calls["n"] == 1:
            raise RuntimeError("simulated crash before saving workflow_id")
        return orig_save(self, run)

    monkeypatch.setattr(ToolSetupRunRepository, "save", _crash_first_save)
    crashed_b = run_tool(lead_b, set_up_tools, [GITHUB, "cli:google"], ToolCall("tu-f1b-1", "set_up_tools"), purpose="check")
    assert crashed_b["status"] == "refused"
    monkeypatch.setattr(ToolSetupRunRepository, "save", orig_save)

    lead_b.id = "agent-TeamArchitect-restarted-1b"
    _tc_b2, wait_b2 = start(lead_b, [GITHUB, "cli:google"], purpose="check")
    run_b = the_run(lead_b)
    assert run_b.workflow_id is not None
    assert all(p.workflow_step_id is not None for p in run_b.pieces)
    await pause_turn(lead_b, wait_b2)
    for req in store(lead_b).list_requests(TEAM):
        await decide(lead_b, req.request_id, AccessReviewChoice.APPROVE)
    wf_b_after = workflow_service_for(lead_b).repository.get(run_b.workflow_id)
    assert wf_b_after is not None
    assert wf_b_after.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_b_after.step("access_google").state is WorkflowStepState.COMPLETE
    assert wf_b_after.incomplete_dependencies(wf_b_after.step(WORK_STEP_ID)) == []

    # Case 1c: crash after service.submit before repository.save, then retry with a DIFFERENT tool.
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
    wf_service_c = workflow_service_for(lead_c)
    orig_submit_c = wf_service_c.submit

    def _crash_after_submit_c(*args, **kwargs):
        orig_submit_c(*args, **kwargs)
        raise RuntimeError("simulated crash after workflow submit")

    monkeypatch.setattr(wf_service_c, "submit", _crash_after_submit_c)
    crashed_c = run_tool(lead_c, set_up_tools, [GITHUB], ToolCall("tu-f1c-1", "set_up_tools"), purpose="check github")
    assert crashed_c["status"] == "refused"
    monkeypatch.setattr(wf_service_c, "submit", orig_submit_c)

    _tc_c2, wait_c2 = start(lead_c, ["cli:google"], purpose="check google instead")
    assert wait_c2.wait_id
    [wf_c] = wf_service_c.repository.for_task(task_id="task-lead", team_id=TEAM)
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

    from custom_agents import access_runtime
    from custom_agents.access_workflows import workflow_service_for
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import (
        DONE,
        PIECE_ACCESS,
        RUN_STOPPED,
        RUN_WAITING,
        STOP_REASON_SUPERSEDED,
        record_access_decision,
    )
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from tests.tool_setup_run_support import OWNER

    # Case 3a: concurrent on_access_decided bumps run version during _reuse_run -> conflict retried cleanly.
    lead_a = lead_agent(tmp_path / "case3a")
    lead_a.task_manager.get_next_task_to_process()
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tc_a1, _wait_a1 = start(lead_a, [GITHUB], purpose="check github")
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
    tc_a2 = ToolCall("tu-f4a-2", "set_up_tools")
    res_a2 = run_tool(lead_a, set_up_tools, [GITHUB], tc_a2, purpose="check github")
    assert res_a2["status"] == "waiting"
    assert len(tc_a2.waits) == 1
    assert triggered_a["done"] is True
    reloaded_a = repo_a.get(run_a1.run_id)
    assert reloaded_a is not None
    assert next(p for p in reloaded_a.pieces if p.kind == PIECE_ACCESS).status == DONE
    assert len(store(lead_a).list_requests(TEAM)) == 1

    # Case 3b: person DENIES req right between _find_reusable_run and reconciliation -> maps to DENIED, no 2nd card.
    lead_b = lead_agent(tmp_path / "case3b")
    lead_b.task_manager.get_next_task_to_process()
    lead_b.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "alice"}, "team_sign_in_app": "not_needed"}},
    )
    _tc_b1, _wait_b1 = start(lead_b, [GITHUB], purpose="check github")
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
    tc_b2 = ToolCall("tu-f4b-2", "set_up_tools")
    res_b2 = run_tool(lead_b, set_up_tools, [GITHUB], tc_b2, purpose="check github")
    assert res_b2["status"] == "not_ready"
    assert tc_b2.waits == []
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
    _tc_c1, _wait_c1 = start(lead_c, [GITHUB, "cli:google"], purpose="check both")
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
    tc_c2 = ToolCall("tu-f4c-2", "set_up_tools")
    res_c2 = run_tool(lead_c, set_up_tools, [GITHUB], tc_c2, purpose="check github only")
    assert res_c2["status"] == "waiting"
    assert len(tc_c2.waits) == 1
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
    from custom_agents.access_workflows import workflow_service_for
    from custom_agents.tool_setup_runs import PIECE_ACCESS

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    orig_stored = AccessRequests._stored

    def _fail_stored(self, request):
        raise RuntimeError("simulated link crash")

    monkeypatch.setattr(AccessRequests, "_stored", _fail_stored)
    crashed = run_tool(lead, set_up_tools, [GITHUB], ToolCall("tu-f3-s1", "set_up_tools"), purpose="check github")
    assert crashed["status"] == "refused"
    monkeypatch.setattr(AccessRequests, "_stored", orig_stored)

    [stored_req] = store(lead).list_requests(TEAM)
    run0 = the_run(lead)
    wf0 = workflow_service_for(lead).repository.get(run0.workflow_id)
    assert wf0 is not None and wf0.step("access_github").request_ids == ()

    # Retry reuses the run and the WAITING request, and links the request onto access_github.
    _tc2, wait2 = start(lead, [GITHUB], purpose="check github")
    run1 = the_run(lead)
    assert run1.run_id == run0.run_id
    assert next(p.request_id for p in run1.pieces if p.kind == PIECE_ACCESS) == stored_req.request_id
    wf1 = workflow_service_for(lead).repository.get(run1.workflow_id)
    assert wf1 is not None and wf1.step("access_github").request_ids == (stored_req.request_id,)

    # Denying the reused request closes the step as blocked_by_person.
    await pause_turn(lead, wait2)
    await decide(lead, stored_req.request_id, AccessReviewChoice.DENY)
    wf2 = workflow_service_for(lead).repository.get(run1.workflow_id)
    assert wf2 is not None and wf2.step("access_github").blocked_by_person is True


@pytest.mark.asyncio
async def test_custody_move_set_up_tools_swaps_request_completes_on_approve_and_closes_on_deny(
    tmp_path: Path, monkeypatch
) -> None:
    """A1 (set_up_tools): custody move withdraws R1; new holder opens R2 replacing R1 on the step,
    Inbox shows only R2, step completes on R2 approve and closes on R2 deny."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import PIECE_ACCESS, RUN_STOPPED, RUN_WAITING, STOP_REASON_SUPERSEDED, WORK_STEP_ID
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    # Branch 1: R2 approved -> access_github completes and unblocks do_the_work.
    lead_ok = lead_agent(tmp_path / "approve")
    lead_ok.task_manager.get_next_task_to_process()
    lead_ok.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {"sign_in": {"state": "signed_in", "account": "me@example.test"}, "team_sign_in_app": "configured"},
        },
    )

    _tc1, wait1 = start(lead_ok, [GITHUB, "cli:google"], purpose="check GitHub and Google")
    await pause_turn(lead_ok, wait1)
    run1 = the_run(lead_ok)
    assert run1.workflow_id is not None
    reqs1 = {r.target.id: r for r in store(lead_ok).list_requests(TEAM)}
    r1_gh = reqs1[GITHUB].request_id
    r1_goog = reqs1["cli:google"].request_id

    # Task moves to a new TeamLead holder: old holder withdraws its WAITING requests with custody-move reason.
    old_agent_id = lead_ok.id
    access_runtime.withdraw_waiting_requests(
        lead_ok, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON
    )
    assert store(lead_ok).get_request(r1_gh).status is AccessRequestStatus.WITHDRAWN
    assert store(lead_ok).get_request(r1_goog).status is AccessRequestStatus.WITHDRAWN
    clear_human_interaction_blocker(lead_ok.task_manager, "task-lead")
    lead_ok.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())

    # New holder calls set_up_tools again.
    lead_ok.id = f"{old_agent_id}-new-holder"
    _tc2, wait2 = start(lead_ok, [GITHUB, "cli:google"], purpose="check GitHub and Google")
    runs = run_repository(lead_ok).for_task(team_id=TEAM, task_id="task-lead")
    assert len(runs) == 2
    old_refreshed = next(r for r in runs if r.run_id == run1.run_id)
    run2 = next(r for r in runs if r.run_id != run1.run_id)
    assert old_refreshed.status == RUN_STOPPED and old_refreshed.stop_reason == STOP_REASON_SUPERSEDED
    assert run2.status == RUN_WAITING and run2.workflow_id == run1.workflow_id

    waiting_cards = store(lead_ok).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert {r.target.id for r in waiting_cards} == {GITHUB, "cli:google"}
    r2_by_tool = {r.target.id: r.request_id for r in waiting_cards}
    assert r2_by_tool[GITHUB] != r1_gh and r2_by_tool["cli:google"] != r1_goog

    # Workflow steps list only R2 as live (not R1) and were transferred (not omitted as setup_superseded).
    wf_svc = workflow_service_for(lead_ok)
    wf_mid = wf_svc.repository.get(run1.workflow_id)
    assert wf_mid is not None
    assert wf_mid.step("access_github").request_ids == (r2_by_tool[GITHUB],)
    assert wf_mid.step("access_google").request_ids == (r2_by_tool["cli:google"],)
    assert wf_mid.step("access_github").state is WorkflowStepState.WAITING
    assert wf_mid.step("access_google").state is WorkflowStepState.WAITING
    assert {p.workflow_step_id for p in run2.pieces if p.kind == PIECE_ACCESS} == {
        "access_github",
        "access_google",
    }

    await pause_turn(lead_ok, wait2)
    await decide(lead_ok, r2_by_tool[GITHUB], AccessReviewChoice.APPROVE)
    await decide(lead_ok, r2_by_tool["cli:google"], AccessReviewChoice.APPROVE)
    assert resumed_outcome(lead_ok)["status"] == "ready"
    wf_done = wf_svc.repository.get(run1.workflow_id)
    assert wf_done is not None
    assert wf_done.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_done.step("access_google").state is WorkflowStepState.COMPLETE
    assert wf_done.incomplete_dependencies(wf_done.step(WORK_STEP_ID)) == []

    # Branch 2: R2 denied -> access_github closes as blocked_by_person / failed.
    lead_deny = lead_agent(tmp_path / "deny")
    lead_deny.task_manager.get_next_task_to_process()
    lead_deny.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    _tc3, wait3 = start(lead_deny, [GITHUB], purpose="check GitHub")
    await pause_turn(lead_deny, wait3)
    run3 = the_run(lead_deny)
    [r1_deny] = store(lead_deny).list_requests(TEAM)
    access_runtime.withdraw_waiting_requests(
        lead_deny, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON
    )
    assert store(lead_deny).get_request(r1_deny.request_id).status is AccessRequestStatus.WITHDRAWN
    clear_human_interaction_blocker(lead_deny.task_manager, "task-lead")
    lead_deny.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())

    lead_deny.id = f"{lead_deny.id}-new-holder"
    _tc4, wait4 = start(lead_deny, [GITHUB], purpose="check GitHub")
    [r2_deny] = store(lead_deny).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert r2_deny.request_id != r1_deny.request_id
    wf_deny_svc = workflow_service_for(lead_deny)
    wf_before_deny = wf_deny_svc.repository.get(run3.workflow_id)
    assert wf_before_deny is not None
    assert wf_before_deny.step("access_github").request_ids == (r2_deny.request_id,)

    await pause_turn(lead_deny, wait4)
    await decide(lead_deny, r2_deny.request_id, AccessReviewChoice.DENY)
    wf_after_deny = wf_deny_svc.repository.get(run3.workflow_id)
    assert wf_after_deny is not None
    assert wf_after_deny.step("access_github").blocked_by_person is True
    assert wf_after_deny.step("access_github").state is WorkflowStepState.FAILED


@pytest.mark.asyncio
async def test_custody_move_set_up_tools_from_stopped_run_reattaches_and_handles_already_held(
    tmp_path: Path, monkeypatch
) -> None:
    """A1 + C03: when run1 already transitioned to RUN_STOPPED after a custody-move withdrawal,
    the new holder's set_up_tools re-attaches open steps both when R2 is needed and when access is already held."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import (
        FAILED,
        PIECE_ACCESS,
        RUN_STOPPED,
        ToolSetupRunV1,
        WORK_STEP_ID,
    )
    from custom_messages.contracts.access_v2 import AccessLevel, GrantV1, SubjectKind, SubjectRefV1, TargetKind, TargetRefV1
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState

    # Case A: run1 already RUN_STOPPED (custody move); new holder needs R2 for single remaining access piece.
    lead_a = lead_agent(tmp_path / "stopped_r2")
    lead_a.task_manager.get_next_task_to_process()
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    _tc1, wait1 = start(lead_a, [GITHUB], purpose="check GitHub")
    await pause_turn(lead_a, wait1)
    run1 = the_run(lead_a)
    [r1] = store(lead_a).list_requests(TEAM)
    access_runtime.withdraw_waiting_requests(
        lead_a, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON
    )
    assert store(lead_a).get_request(r1.request_id).status is AccessRequestStatus.WITHDRAWN
    # Simulate run1 having settled to RUN_STOPPED before the new holder runs set_up_tools.
    repo_a = run_repository(lead_a)
    p_acc = next(p for p in run1.pieces if p.kind == PIECE_ACCESS)
    stopped_run1: ToolSetupRunV1 = run1.with_piece(p_acc.model_copy(update={"status": FAILED})).model_copy(
        update={"status": RUN_STOPPED, "stop_reason": p_acc.piece_id}
    )
    repo_a.save(stopped_run1)
    clear_human_interaction_blocker(lead_a.task_manager, "task-lead")
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())

    # Sign-in finished in the meantime, so only 1 access piece remains (not needs_workflow).
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"}},
    )
    lead_a.id = f"{lead_a.id}-new-holder"
    _tc2, wait2 = start(lead_a, [GITHUB], purpose="check GitHub")
    runs_a = repo_a.for_task(team_id=TEAM, task_id="task-lead")
    run2 = next(r for r in runs_a if r.run_id != run1.run_id)
    assert run2.workflow_id == run1.workflow_id
    assert next(p for p in run2.pieces if p.kind == PIECE_ACCESS).workflow_step_id == "access_github"
    [r2] = store(lead_a).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert r2.request_id != r1.request_id

    await pause_turn(lead_a, wait2)
    await decide(lead_a, r2.request_id, AccessReviewChoice.APPROVE)
    assert resumed_outcome(lead_a)["status"] == "ready"
    wf_a_svc = workflow_service_for(lead_a)
    wf_a = wf_a_svc.repository.get(run1.workflow_id)
    assert wf_a is not None
    assert wf_a.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_a.step("access_github").request_ids == (r2.request_id,)
    # F3: leftover sign_in_github step from the stopped prior run is omitted as superseded so do_the_work can start.
    assert wf_a.step("sign_in_github").state is WorkflowStepState.OMITTED
    assert wf_a.step("sign_in_github").superseded is True
    assert wf_a.incomplete_dependencies(wf_a.step(WORK_STEP_ID)) == []
    from custom_messages.contracts.access_workflow_v2 import WorkflowProgressV2

    started_work = wf_a_svc.progress(
        wf_a, WorkflowProgressV2(step_id=WORK_STEP_ID, state="running", summary="Starting work")
    )
    assert started_work.step(WORK_STEP_ID).state is WorkflowStepState.RUNNING

    # Case B: run1 already RUN_STOPPED (custody move); access is ALREADY HELD when new holder calls set_up_tools.
    lead_b = lead_agent(tmp_path / "stopped_held")
    lead_b.task_manager.get_next_task_to_process()
    lead_b.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    _tc3, wait3 = start(lead_b, [GITHUB], purpose="check GitHub")
    await pause_turn(lead_b, wait3)
    run_b1 = the_run(lead_b)
    [r1_b] = store(lead_b).list_requests(TEAM)
    access_runtime.withdraw_waiting_requests(
        lead_b, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON
    )
    assert store(lead_b).get_request(r1_b.request_id).status is AccessRequestStatus.WITHDRAWN
    repo_b = run_repository(lead_b)
    p_acc_b = next(p for p in run_b1.pieces if p.kind == PIECE_ACCESS)
    repo_b.save(
        run_b1.with_piece(p_acc_b.model_copy(update={"status": FAILED})).model_copy(
            update={"status": RUN_STOPPED, "stop_reason": p_acc_b.piece_id}
        )
    )
    clear_human_interaction_blocker(lead_b.task_manager, "task-lead")
    lead_b.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())

    # Grant read access to TeamLead right as _ask_for_access runs (simulating a grant arriving between check_tools
    # and _ask_for_access so the access piece finishes DONE with request_id=None and clears R1 via _clear_superseded).
    from access_control.entities import agent_type_id
    from custom_tools.providers import tool_setup as tool_setup_mod
    from tests.tool_setup_run_support import OWNER as SETUP_OWNER

    access_svc = access_runtime.runtime_access(lead_b).service
    orig_ask = tool_setup_mod._Start._ask_for_access

    def _grant_then_ask(self, run):
        access_svc.grant_by_person(
            SETUP_OWNER,
            GrantV1(
                grant_id="grant-lead-gh-held",
                team_id=TEAM,
                subject=SubjectRefV1(
                    kind=SubjectKind.AGENT_TYPE, id=agent_type_id(TEAM, lead_b.named_agent_type)
                ),
                target=TargetRefV1(kind=TargetKind.TOOL, id=GITHUB),
                level=AccessLevel.READ,
                for_person_id=SETUP_OWNER.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=SETUP_OWNER.person_id),
                created_at_utc=access_svc.clock(),
            ),
        )
        return orig_ask(self, run)

    monkeypatch.setattr(tool_setup_mod._Start, "_ask_for_access", _grant_then_ask)
    lead_b.id = f"{lead_b.id}-new-holder"
    _tc4, _wait4 = start(lead_b, [GITHUB], purpose="check GitHub")
    wf_b = workflow_service_for(lead_b).repository.get(run_b1.workflow_id)
    assert wf_b is not None
    assert wf_b.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_b.step("access_github").request_ids == ()
    assert wf_b.step(WORK_STEP_ID).step_id == WORK_STEP_ID


@pytest.mark.asyncio
async def test_c03_set_up_tools_step_transfer_never_relinks_denied_superseded_or_live_waiting_steps(
    tmp_path: Path, monkeypatch
) -> None:
    """C03: a step from a denied prior run is never re-linked; a step omitted as setup_superseded is never
    re-opened; and with two waiting runs, the live one keeps its own step."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import (
        DENIED,
        DONE,
        PIECE_ACCESS,
        RUN_STOPPED,
        RUN_WAITING,
        RunPieceV1,
        STOP_REASON_SUPERSEDED,
        ToolSetupRunV1,
    )
    from custom_messages.contracts.access_workflow_v2 import WorkflowStepState
    from custom_tools.providers.tool_setup import _transfer_workflow_steps

    # 1. Step from a denied prior run is never re-linked (neither by _transfer_workflow_steps nor by set_up_tools).
    lead_d = lead_agent(tmp_path / "denied_prior")
    lead_d.task_manager.get_next_task_to_process()
    lead_d.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    _tc1, wait1 = start(lead_d, [GITHUB], purpose="check GitHub")
    await pause_turn(lead_d, wait1)
    run_d1 = the_run(lead_d)
    [r1_d] = store(lead_d).list_requests(TEAM)
    await decide(lead_d, r1_d.request_id, AccessReviewChoice.DENY)
    refreshed_d1 = run_repository(lead_d).get(run_d1.run_id)
    assert refreshed_d1 is not None and refreshed_d1.status == RUN_STOPPED

    wf_d_svc = workflow_service_for(lead_d)
    wf_d_before = wf_d_svc.repository.get(run_d1.workflow_id)
    assert wf_d_before is not None and wf_d_before.step("access_github").blocked_by_person is True

    # Direct check (C13): a stopped run with a DENIED piece is never eligible for workflow inheritance.
    from custom_tools.providers import tool_setup as tool_setup_mod

    starter_d = tool_setup_mod._Start(
        lead_d, SimpleNamespace(tool_use={"toolUseId": "tu-denied-check"}), level="read", worker="", purpose="check"
    )
    assert starter_d._eligible_stopped_prior(refreshed_d1) is False
    assert starter_d._prior_open_workflow_id([], [refreshed_d1]) is None

    # Calling set_up_tools again (even after sign-in finished) is refused by the denied-step guard AND the denied
    # prior run is never eligible for workflow inheritance or step re-linking.
    clear_human_interaction_blocker(lead_d.task_manager, "task-lead")
    lead_d.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"}},
    )
    retry_d = call(lead_d, [GITHUB], ToolCall("tu-denied-retry", "set_up_tools"), purpose="check GitHub again")
    assert retry_d["status"] == "refused" and "denied" in retry_d["reason"].lower()
    runs_d = run_repository(lead_d).for_task(team_id=TEAM, task_id="task-lead")
    run_d2 = next(r for r in runs_d if r.run_id != run_d1.run_id)
    assert run_d2.workflow_id is None
    assert all(p.workflow_step_id is None for p in run_d2.pieces)
    wf_d_after = wf_d_svc.repository.get(run_d1.workflow_id)
    assert wf_d_after is not None and wf_d_after.step("access_github").blocked_by_person is True
    assert wf_d_after.step("access_github").state is WorkflowStepState.FAILED

    # 2. A step omitted as setup_superseded is never re-opened or re-linked.
    lead_s = lead_agent(tmp_path / "superseded_prior")
    lead_s.task_manager.get_next_task_to_process()
    lead_s.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {"sign_in": {"state": "signed_in", "account": "me@example.test"}, "team_sign_in_app": "configured"},
        },
    )
    _tc3, _wait3 = start(lead_s, [GITHUB, "cli:google"], purpose="check GitHub and Google")
    run_s1 = the_run(lead_s)
    # Supersede with GitHub-only so access_google is omitted as setup_superseded.
    _tc4, _wait4 = start(lead_s, [GITHUB], purpose="check GitHub only")
    wf_s_svc = workflow_service_for(lead_s)
    wf_s = wf_s_svc.repository.get(run_s1.workflow_id)
    assert wf_s is not None
    assert wf_s.step("access_google").state is WorkflowStepState.OMITTED
    assert wf_s.step("access_google").superseded is True

    # Even if a later run asks for Google again, access_google stays OMITTED and is never re-linked.
    open_map = {
        step.step_id: tuple(step.request_ids)
        for step in wf_s.steps
        if step.state in {WorkflowStepState.PENDING, WorkflowStepState.RUNNING, WorkflowStepState.WAITING}
        and not step.blocked_by_person
    }
    assert "access_google" not in open_map
    prior_s1 = run_repository(lead_s).get(run_s1.run_id)
    assert prior_s1 is not None and prior_s1.stop_reason == STOP_REASON_SUPERSEDED
    candidate = ToolSetupRunV1(
        run_id="run-candidate",
        team_id=TEAM,
        person_id="owner-1",
        task_id="task-lead",
        agent_id="agent-new",
        agent_type=lead_s.named_agent_type,
        tool_ids=("cli:google",),
        level="read",
        pieces=(RunPieceV1(piece_id="p-goog", tool_id="cli:google", kind=PIECE_ACCESS, status=DONE),),
    )
    updated, transferred = _transfer_workflow_steps(
        candidate,
        prior_s1,
        open_step_requests=open_map,
        replaceable_withdrawn_requests=frozenset(
            p.request_id for p in prior_s1.pieces if p.request_id
        ),
    )
    assert transferred == set()
    assert updated.pieces[0].workflow_step_id is None
    wf_s_again = wf_s_svc.repository.get(run_s1.workflow_id)
    assert wf_s_again is not None and wf_s_again.step("access_google").state is WorkflowStepState.OMITTED

    # 3. With two waiting runs, the live one keeps its own step untouched.
    live_piece = RunPieceV1(
        piece_id="p-live",
        tool_id=GITHUB,
        kind=PIECE_ACCESS,
        status=RUN_WAITING,
        request_id="req-live",
        workflow_step_id="access_github",
    )
    prior_same_step = ToolSetupRunV1(
        run_id="run-prior",
        team_id=TEAM,
        person_id="owner-1",
        task_id="task-lead",
        agent_id="agent-old",
        agent_type=lead_s.named_agent_type,
        tool_ids=(GITHUB,),
        level="read",
        pieces=(live_piece.model_copy(update={"request_id": "req-old", "status": DENIED}),),
    )
    other_active = ToolSetupRunV1(
        run_id="run-other",
        team_id=TEAM,
        person_id="owner-1",
        task_id="task-lead",
        agent_id="agent-other",
        agent_type=lead_s.named_agent_type,
        tool_ids=(GITHUB,),
        level="read",
        pieces=(RunPieceV1(piece_id="p-new", tool_id=GITHUB, kind=PIECE_ACCESS, status=RUN_WAITING, request_id="req-new"),),
    )
    # Denied prior piece is rejected, AND reserved_step_ids protects live_run's step even for a non-denied prior piece.
    out_denied, moved_denied = _transfer_workflow_steps(
        other_active,
        prior_same_step,
        open_step_requests={"access_github": ("req-new",)},
    )
    assert moved_denied == set() and out_denied.pieces[0].workflow_step_id is None

    prior_non_denied = prior_same_step.with_piece(
        prior_same_step.pieces[0].model_copy(update={"status": "failed"})
    )
    out_reserved, moved_reserved = _transfer_workflow_steps(
        other_active,
        prior_non_denied,
        open_step_requests={"access_github": ("req-new",)},
        reserved_step_ids=frozenset({"access_github"}),
    )
    assert moved_reserved == set() and out_reserved.pieces[0].workflow_step_id is None

    # End-to-end set_up_tools case (C13): a second live WAITING run holding access_github causes
    # _live_waiting_step_ids to reserve that step so the new run never steals it from the live run.
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents.tool_setup_runs import FAILED

    lead_live = lead_agent(tmp_path / "live_waiting_step")
    lead_live.task_manager.get_next_task_to_process()
    lead_live.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    _tc_l1, wait_l1 = start(lead_live, [GITHUB], purpose="check GitHub")
    await pause_turn(lead_live, wait_l1)
    run_l1 = the_run(lead_live)
    access_runtime.withdraw_waiting_requests(
        lead_live, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON
    )
    repo_live = run_repository(lead_live)
    p_acc_l1 = next(p for p in run_l1.pieces if p.kind == PIECE_ACCESS)
    repo_live.save(
        run_l1.with_piece(p_acc_l1.model_copy(update={"status": FAILED})).model_copy(
            update={"status": RUN_STOPPED, "stop_reason": p_acc_l1.piece_id}
        )
    )
    clear_human_interaction_blocker(lead_live.task_manager, "task-lead")
    lead_live.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"}},
    )

    live_holder_run = ToolSetupRunV1(
        run_id="run-concurrent-live-holder",
        team_id=TEAM,
        person_id=run_l1.person_id,
        person_roles=run_l1.person_roles,
        task_id="task-lead",
        agent_id="agent-concurrent-holder",
        agent_type=lead_live.named_agent_type,
        tool_ids=(GITHUB,),
        level="read",
        workflow_id=run_l1.workflow_id,
        status=RUN_WAITING,
        pieces=(
            RunPieceV1(
                piece_id="p-concurrent",
                tool_id=GITHUB,
                kind=PIECE_ACCESS,
                status=RUN_WAITING,
                request_id="req-concurrent-live",
                workflow_step_id="access_github",
            ),
        ),
    )
    orig_ask = tool_setup_mod._Start._ask_for_access

    def _insert_concurrent_live_run(self, run):
        repo_live.create(live_holder_run)
        return orig_ask(self, run)

    monkeypatch.setattr(tool_setup_mod._Start, "_ask_for_access", _insert_concurrent_live_run)
    lead_live.id = f"{lead_live.id}-new-holder"
    _tc_l2, _wait_l2 = start(lead_live, [GITHUB], purpose="check GitHub")
    runs_live = repo_live.for_task(team_id=TEAM, task_id="task-lead")
    new_run = next(r for r in runs_live if r.run_id not in {run_l1.run_id, live_holder_run.run_id})
    stored_live = repo_live.get(live_holder_run.run_id)
    assert stored_live is not None and stored_live.status == RUN_WAITING
    assert stored_live.pieces[0].workflow_step_id == "access_github"
    assert all(p.workflow_step_id is None for p in new_run.pieces)


@pytest.mark.asyncio
async def test_c11_set_up_tools_non_custody_stopped_run_never_donates_workflow_or_steps(
    tmp_path: Path, monkeypatch
) -> None:
    """C11: runs stopped by a failed setup page or a person-withdrawn access request never donate their workflow
    or open steps to a later set_up_tools call; only custody-move stopped runs do."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import FAILED, PIECE_ACCESS, RUN_STOPPED
    from custom_tools.providers import tool_setup as tool_setup_mod

    # 1. Stopped by a failed setup page (access already approved -> only 1 sign_in piece remains on retry).
    lead_page = lead_agent(tmp_path / "failed_page")
    lead_page.task_manager.get_next_task_to_process()
    lead_page.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    _tc1, wait1 = start(lead_page, [GITHUB], purpose="check GitHub")
    await pause_turn(lead_page, wait1)
    run_p1 = the_run(lead_page)
    assert run_p1.workflow_id is not None
    [r1_p] = store(lead_page).list_requests(TEAM)
    await decide(lead_page, r1_p.request_id, AccessReviewChoice.APPROVE)
    repo_p = run_repository(lead_page)
    refreshed_p1 = repo_p.get(run_p1.run_id)
    assert refreshed_p1 is not None
    p_page = next(p for p in refreshed_p1.pieces if p.kind != PIECE_ACCESS)
    stopped_page_run = refreshed_p1.with_piece(
        p_page.model_copy(update={"status": FAILED, "note": "The sign-in page failed."})
    ).model_copy(update={"status": RUN_STOPPED, "stop_reason": p_page.piece_id})
    repo_p.save(stopped_page_run)
    clear_human_interaction_blocker(lead_page.task_manager, "task-lead")
    lead_page.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())

    starter_p = tool_setup_mod._Start(
        lead_page, SimpleNamespace(tool_use={"toolUseId": "tu-check-page"}), level="read", worker="", purpose="check"
    )
    assert starter_p._eligible_stopped_prior(stopped_page_run) is False
    assert starter_p._prior_open_workflow_id([], [stopped_page_run]) is None

    _tc2, _wait2 = start(lead_page, [GITHUB], purpose="check GitHub again")
    runs_p = repo_p.for_task(team_id=TEAM, task_id="task-lead")
    run_p2 = next(r for r in runs_p if r.run_id != run_p1.run_id)
    assert run_p2.workflow_id is None
    assert all(p.workflow_step_id is None for p in run_p2.pieces)

    # 2. Stopped by a person-withdrawn access request (not a custody move).
    lead_w = lead_agent(tmp_path / "person_withdrawn")
    lead_w.task_manager.get_next_task_to_process()
    lead_w.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    _tc3, wait3 = start(lead_w, [GITHUB], purpose="check GitHub")
    await pause_turn(lead_w, wait3)
    run_w1 = the_run(lead_w)
    assert run_w1.workflow_id is not None
    [r1_w] = store(lead_w).list_requests(TEAM)
    access_runtime.runtime_requests(lead_w).withdraw(r1_w.request_id, why="Withdrawn by the person.")
    repo_w = run_repository(lead_w)
    p_acc_w = next(p for p in run_w1.pieces if p.kind == PIECE_ACCESS)
    stopped_withdrawn_run = run_w1.with_piece(
        p_acc_w.model_copy(update={"status": FAILED})
    ).model_copy(update={"status": RUN_STOPPED, "stop_reason": p_acc_w.piece_id})
    repo_w.save(stopped_withdrawn_run)
    clear_human_interaction_blocker(lead_w.task_manager, "task-lead")
    lead_w.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"}},
    )

    starter_w = tool_setup_mod._Start(
        lead_w, SimpleNamespace(tool_use={"toolUseId": "tu-check-withdrawn"}), level="read", worker="", purpose="check"
    )
    assert starter_w._eligible_stopped_prior(stopped_withdrawn_run) is False
    assert starter_w._prior_open_workflow_id([], [stopped_withdrawn_run]) is None

    _tc4, _wait4 = start(lead_w, [GITHUB], purpose="check GitHub again")
    runs_w = repo_w.for_task(team_id=TEAM, task_id="task-lead")
    run_w2 = next(r for r in runs_w if r.run_id != run_w1.run_id)
    assert run_w2.workflow_id is None
    assert all(p.workflow_step_id is None for p in run_w2.pieces)


@pytest.mark.asyncio
async def test_c05_set_up_tools_unreplaced_custody_move_shows_task_moved_explanation(
    tmp_path: Path, monkeypatch
) -> None:
    """C05: an unreplaced custody-move request on a set_up_tools access step reports task_moved_to_another_agent;
    when a step also holds an active WAITING setup page, setup_explanation keeps precedence while still listing the
    request as task_moved."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents.access_workflows import OUTCOME_TASK_MOVED, review_label
    from custom_messages.contracts.access_workflow_v2 import WorkflowSetupLinkV2

    lead = lead_agent(tmp_path)
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})

    _tc1, wait1 = start(lead, [GITHUB], purpose="check GitHub")
    await pause_turn(lead, wait1)
    run1 = the_run(lead)
    assert run1.workflow_id is not None
    [r1] = store(lead).list_requests(TEAM)
    access_runtime.withdraw_waiting_requests(
        lead, task_id="task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON
    )
    assert store(lead).get_request(r1.request_id).status is AccessRequestStatus.WITHDRAWN

    wf_svc = workflow_service_for(lead)
    record = wf_svc.repository.get(run1.workflow_id)
    assert record is not None
    evidence = {step["step_id"]: step for step in wf_svc.evidence(record)}
    acc_step = evidence["access_github"]
    assert acc_step["reason_code"] == "task_moved_to_another_agent"
    assert review_label(acc_step) == "Task moved to another agent; the new agent will ask again if needed"
    assert len(acc_step["requests"]) == 1
    req_view = acc_step["requests"][0]
    assert req_view["request_id"] == r1.request_id
    assert req_view["kind"] == "access"
    assert req_view["target"] == GITHUB
    assert req_view["level"] == "read"
    assert req_view["outcome"] == OUTCOME_TASK_MOVED

    # When a step ALSO has an active WAITING setup page, setup_explanation ("waiting_for_setup") takes precedence
    # for reason_code, while the request line still reports OUTCOME_TASK_MOVED.
    combined_step = record.step("access_github").model_copy(
        update={
            "setups": (
                WorkflowSetupLinkV2(
                    setup_request_id="setup-1",
                    tool_id=GITHUB,
                    kind="sign_in",
                    owner="person",
                    status="waiting",
                    from_task_id="task-lead",
                ),
            )
        }
    )
    combined_record = record.model_copy(
        update={"steps": tuple(combined_step if s.step_id == "access_github" else s for s in record.steps)}
    )
    combined_ev = {step["step_id"]: step for step in wf_svc.evidence(combined_record)}["access_github"]
    assert combined_ev["reason_code"] == "waiting_for_setup"
    assert combined_ev["requests"][0]["outcome"] == OUTCOME_TASK_MOVED


@pytest.mark.asyncio
async def test_f1_stale_holder_periodic_wait_recovery_skips_custody_moved_task(
    tmp_path: Path, monkeypatch
) -> None:
    """F1: after another agent takes over (or releases) task custody, the old holder's periodic wait recovery
    skips rebinding so its delayed custody release cannot withdraw the new holder's live card."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents import access_request_runtime, tool_setup_run_runtime
    from custom_agents.task_human_interaction_blockers import (
        ACCESS_REQUEST_BLOCKER,
        record_human_interaction_blocker,
    )
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.access_v2 import AccessLevel, TargetKind, TargetRefV1
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_tools.runtime_context import task_work

    def _take_over_custody(old_agent, new_id: str, task_id: str) -> TaskManager:
        mgr_b = TaskManager(storage_settings=old_agent.task_manager.storage_settings)
        mgr_b.set_owner_identity(new_id, old_agent.named_agent_type, TEAM, old_agent.named_agent_type)
        info = old_agent.task_manager.get_task_info(task_id)
        assert mgr_b.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
            MessageHeader(from_agent_id="gateway-route"),
            info.meta if info is not None else MessageMeta(),
            owner_person_id=None,
            custody_takeover_from=old_agent.id,
        )
        return mgr_b

    # Part 1: plain access request via resume_decided_access_waits (probe 1).
    lead_a = lead_agent(tmp_path / "f1_access")
    lead_a.task_manager.get_next_task_to_process()
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    requests = access_runtime.runtime_requests(lead_a)
    with task_work("task-lead"):
        principal_a, person, task_id = access_runtime.task_access(lead_a, access_runtime.runtime_access(lead_a))
    r1 = requests.submit(
        requester=principal_a,
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id=GITHUB),
        level=AccessLevel.READ,
        reason="Need GitHub read",
        task_id=task_id,
    ).request
    assert r1 is not None and r1.requester_agent_id == lead_a.id
    record_human_interaction_blocker(
        lead_a.task_manager,
        task_id,
        {"kind": ACCESS_REQUEST_BLOCKER, "access_request_id": r1.request_id, "access_request_ids": [r1.request_id]},
    )
    lead_a.task_manager.update_main_task_state(task_id, ProgressState.WAITING, datetime.now().isoformat())

    new_id = f"{lead_a.id}-new-holder"
    mgr_b = _take_over_custody(lead_a, new_id, task_id)
    principal_b = principal_a.__class__(
        agent_id=new_id,
        agent_type=principal_a.agent_type,
        role=principal_a.role,
        team_id=principal_a.team_id,
        work_id=principal_a.work_id,
    )
    outcome2 = requests.submit(
        requester=principal_b,
        person=person,
        target=TargetRefV1(kind=TargetKind.TOOL, id=GITHUB),
        level=AccessLevel.READ,
        reason="Need GitHub read",
        task_id=task_id,
    )
    assert outcome2.reused is True and outcome2.request is not None
    assert requests.service.store.get_request(r1.request_id).requester_agent_id == new_id

    assert await access_request_runtime.resume_decided_access_waits(lead_a, now=10_000.0) == 0
    assert requests.service.store.get_request(r1.request_id).requester_agent_id == new_id
    access_runtime.withdraw_waiting_requests(lead_a, task_id, why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    after_late_release = requests.service.store.get_request(r1.request_id)
    assert after_late_release is not None
    assert after_late_release.status is AccessRequestStatus.WAITING
    assert after_late_release.requester_agent_id == new_id

    # Absent custody row (B took over and later released) also prevents A from rebinding.
    mgr_b.runtime_state_store.clear_task_runtime(new_id)
    assert mgr_b.runtime_state_store.get_task_custody(TEAM, [task_id]) == {}
    assert await access_request_runtime.resume_decided_access_waits(lead_a, now=20_000.0) == 0
    assert requests.service.store.get_request(r1.request_id).requester_agent_id == new_id

    # Part 2: set_up_tools via resume_ended_setup_runs -> _reconcile_recovered_run (probe 1b).
    lead_s = lead_agent(tmp_path / "f1_setup")
    lead_s.task_manager.get_next_task_to_process()
    lead_s.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {"sign_in": {"state": "signed_in", "account": "me@example.test"}, "team_sign_in_app": "configured"},
        },
    )
    _tc1, wait1 = start(lead_s, [GITHUB, "cli:google"], purpose="check both")
    await pause_turn(lead_s, wait1)
    reqs = store(lead_s).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert len(reqs) == 2
    new_s_id = f"{lead_s.id}-new-holder"
    _take_over_custody(lead_s, new_s_id, "task-lead")
    store(lead_s).rebind_requests(
        TEAM, [r.request_id for r in reqs], agent_type=lead_s.named_agent_type, to_agent_id=new_s_id
    )
    assert all(store(lead_s).get_request(r.request_id).requester_agent_id == new_s_id for r in reqs)

    assert await tool_setup_run_runtime.resume_ended_setup_runs(lead_s, now=10_000.0, at_start=True) == 0
    assert all(store(lead_s).get_request(r.request_id).requester_agent_id == new_s_id for r in reqs)
    access_runtime.withdraw_waiting_requests(lead_s, "task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    assert all(
        store(lead_s).get_request(r.request_id).status is AccessRequestStatus.WAITING
        and store(lead_s).get_request(r.request_id).requester_agent_id == new_s_id
        for r in reqs
    )


@pytest.mark.asyncio
async def test_f2_set_up_tools_crash_before_attach_or_supersede_recovers_on_retry(
    tmp_path: Path, monkeypatch
) -> None:
    """F2: crashing before stopped-prior step attach (or single-piece orphan supersede) persists workflow_id
    and reconciles step attachment on retry via _reuse_run so approval completes steps and unblocks do_the_work."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents import tool_setup_run_runtime
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import PIECE_ACCESS, RUN_STOPPED, RUN_WAITING, WORK_STEP_ID
    from custom_messages.contracts.access_workflow_v2 import WorkflowProgressV2, WorkflowStepState
    from custom_tools.providers import tool_setup as tool_setup_mod

    # Case A (probe 2a): prior run stopped by custody move; crash on first _attach_stopped_workflow_steps, then retry.
    lead_a = lead_agent(tmp_path / "f2a")
    lead_a.task_manager.get_next_task_to_process()
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {"sign_in": {"state": "signed_in", "account": "me@example.test"}, "team_sign_in_app": "configured"},
        },
    )
    _tc1, wait1 = start(lead_a, [GITHUB, "cli:google"], purpose="check both")
    await pause_turn(lead_a, wait1)
    run1 = the_run(lead_a)
    assert run1.workflow_id is not None

    old_id = lead_a.id
    access_runtime.withdraw_waiting_requests(lead_a, "task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    reconciled, _ = tool_setup_run_runtime.reconcile_setup_run(lead_a, run1, update_agent_id=False)
    stopped_run1 = run_repository(lead_a).save(tool_setup_run_runtime.settle(reconciled))
    assert stopped_run1.status == RUN_STOPPED

    clear_human_interaction_blocker(lead_a.task_manager, "task-lead")
    lead_a.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    lead_a.id = f"{old_id}-new-holder"

    real_attach = tool_setup_mod._Start._attach_stopped_workflow_steps
    attach_calls = {"n": 0}

    def _crash_attach_once(self, *args, **kwargs):
        attach_calls["n"] += 1
        if attach_calls["n"] == 1:
            raise RuntimeError("simulated crash before attach")
        return real_attach(self, *args, **kwargs)

    monkeypatch.setattr(tool_setup_mod._Start, "_attach_stopped_workflow_steps", _crash_attach_once)
    crashed = call(lead_a, [GITHUB, "cli:google"], ToolCall("tu-f2a-crash", "set_up_tools"), purpose="check both")
    assert crashed["status"] == "refused"

    # Retry reuses run2 and attaches both workflow steps.
    _tc2, wait2 = start(lead_a, [GITHUB, "cli:google"], purpose="check both")
    assert attach_calls["n"] == 2
    runs_a = run_repository(lead_a).for_task(team_id=TEAM, task_id="task-lead")
    run2 = next(r for r in runs_a if r.run_id != run1.run_id)
    assert run2.status == RUN_WAITING and run2.workflow_id == run1.workflow_id
    assert {p.workflow_step_id for p in run2.pieces if p.kind == PIECE_ACCESS} == {"access_github", "access_google"}

    await pause_turn(lead_a, wait2)
    waiting_a = store(lead_a).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert len(waiting_a) == 2
    for req in waiting_a:
        await decide(lead_a, req.request_id, AccessReviewChoice.APPROVE)
    assert resumed_outcome(lead_a)["status"] == "ready"
    wf_a_svc = workflow_service_for(lead_a)
    wf_a = wf_a_svc.repository.get(run1.workflow_id)
    assert wf_a is not None
    assert wf_a.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_a.step("access_google").state is WorkflowStepState.COMPLETE
    started_a = wf_a_svc.progress(wf_a, WorkflowProgressV2(step_id=WORK_STEP_ID, state="running", summary="Go"))
    assert started_a.step(WORK_STEP_ID).state is WorkflowStepState.RUNNING

    # Case B (probe 2b): single-piece replacement run (needs_workflow=False) crashes before _supersede_orphaned_runs.
    lead_b = lead_agent(tmp_path / "f2b")
    lead_b.task_manager.get_next_task_to_process()
    lead_b.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(monkeypatch, {GITHUB: SIGNED_OUT})
    _tc3, wait3 = start(lead_b, [GITHUB], purpose="check GitHub")
    await pause_turn(lead_b, wait3)
    run_b1 = the_run(lead_b)
    assert run_b1.workflow_id is not None

    old_b_id = lead_b.id
    access_runtime.withdraw_waiting_requests(lead_b, "task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"}},
    )
    clear_human_interaction_blocker(lead_b.task_manager, "task-lead")
    lead_b.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    lead_b.id = f"{old_b_id}-new-holder"

    real_supersede = tool_setup_mod._Start._supersede_orphaned_runs
    supersede_calls = {"n": 0}

    def _crash_supersede_once(self, *args, **kwargs):
        supersede_calls["n"] += 1
        if supersede_calls["n"] == 1:
            raise RuntimeError("simulated crash before supersede")
        return real_supersede(self, *args, **kwargs)

    monkeypatch.setattr(tool_setup_mod._Start, "_supersede_orphaned_runs", _crash_supersede_once)
    crashed_b = call(lead_b, [GITHUB], ToolCall("tu-f2b-crash", "set_up_tools"), purpose="check GitHub")
    assert crashed_b["status"] == "refused"

    # Retry reuses run_b2 with persisted workflow_id, keeps access_github live, and omits sign_in_github.
    _tc4, wait4 = start(lead_b, [GITHUB], purpose="check GitHub")
    runs_b = run_repository(lead_b).for_task(team_id=TEAM, task_id="task-lead")
    run_b2 = next(r for r in runs_b if r.run_id != run_b1.run_id)
    assert run_b2.workflow_id == run_b1.workflow_id
    assert next(p for p in run_b2.pieces if p.kind == PIECE_ACCESS).workflow_step_id == "access_github"

    [r2_b] = store(lead_b).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    wf_b_svc = workflow_service_for(lead_b)
    wf_b_mid = wf_b_svc.repository.get(run_b1.workflow_id)
    assert wf_b_mid is not None
    assert wf_b_mid.step("access_github").state is WorkflowStepState.WAITING
    assert wf_b_mid.step("access_github").request_ids == (r2_b.request_id,)
    assert wf_b_mid.step("sign_in_github").state is WorkflowStepState.OMITTED

    await pause_turn(lead_b, wait4)
    await decide(lead_b, r2_b.request_id, AccessReviewChoice.APPROVE)
    wf_b_done = wf_b_svc.repository.get(run_b1.workflow_id)
    assert wf_b_done is not None and wf_b_done.step("access_github").state is WorkflowStepState.COMPLETE
    started_b = wf_b_svc.progress(wf_b_done, WorkflowProgressV2(step_id=WORK_STEP_ID, state="running", summary="Go"))
    assert started_b.step(WORK_STEP_ID).state is WorkflowStepState.RUNNING


@pytest.mark.asyncio
async def test_f3_stopped_prior_out_of_band_ready_steps_close_so_do_the_work_starts(
    tmp_path: Path, monkeypatch
) -> None:
    """F3: when tools become ready out-of-band after a custody-move-stopped setup run (partially or completely),
    leftover open steps on the workflow close as omitted so do_the_work is never blocked."""

    from access_control.entities import agent_type_id
    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents import tool_setup_run_runtime
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import RUN_STOPPED, WORK_STEP_ID
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        GrantV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from custom_messages.contracts.access_workflow_v2 import WorkflowProgressV2, WorkflowStepState
    from tests.tool_setup_run_support import OWNER as SETUP_OWNER

    def _grant_read(agent, grant_id: str, tool_id: str) -> None:
        svc = access_runtime.runtime_access(agent).service
        svc.grant_by_person(
            SETUP_OWNER,
            GrantV1(
                grant_id=grant_id,
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type_id(TEAM, agent.named_agent_type)),
                target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
                level=AccessLevel.READ,
                for_person_id=SETUP_OWNER.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=SETUP_OWNER.person_id),
                created_at_utc=svc.clock(),
            ),
        )

    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {"sign_in": {"state": "signed_in", "account": "me@example.test"}, "team_sign_in_app": "configured"},
        },
    )

    # Part 1 (probe 3): one of two tools granted out-of-band before B calls set_up_tools.
    lead_1 = lead_agent(tmp_path / "f3_partial")
    lead_1.task_manager.get_next_task_to_process()
    lead_1.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    _tc1, wait1 = start(lead_1, [GITHUB, "cli:google"], purpose="check both")
    await pause_turn(lead_1, wait1)
    run1 = the_run(lead_1)
    old_id = lead_1.id
    access_runtime.withdraw_waiting_requests(lead_1, "task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    reconciled, _ = tool_setup_run_runtime.reconcile_setup_run(lead_1, run1, update_agent_id=False)
    assert run_repository(lead_1).save(tool_setup_run_runtime.settle(reconciled)).status == RUN_STOPPED

    _grant_read(lead_1, "grant-f3-google", "cli:google")
    clear_human_interaction_blocker(lead_1.task_manager, "task-lead")
    lead_1.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    lead_1.id = f"{old_id}-new-holder"

    _tc2, wait2 = start(lead_1, [GITHUB, "cli:google"], purpose="check both")
    await pause_turn(lead_1, wait2)
    [r3] = store(lead_1).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert r3.target.id == GITHUB
    await decide(lead_1, r3.request_id, AccessReviewChoice.APPROVE)
    assert resumed_outcome(lead_1)["status"] == "ready"

    wf1_svc = workflow_service_for(lead_1)
    wf1 = wf1_svc.repository.get(run1.workflow_id)
    assert wf1 is not None
    assert wf1.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf1.step("access_google").state is WorkflowStepState.OMITTED
    assert wf1.step("access_google").superseded is True
    assert wf1.incomplete_dependencies(wf1.step(WORK_STEP_ID)) == []
    assert wf1_svc.progress(wf1, WorkflowProgressV2(step_id=WORK_STEP_ID, state="running", summary="Go")).step(
        WORK_STEP_ID
    ).state is WorkflowStepState.RUNNING

    # Part 2: BOTH tools granted out-of-band before B calls set_up_tools (not plan.pieces).
    lead_2 = lead_agent(tmp_path / "f3_all_ready")
    lead_2.task_manager.get_next_task_to_process()
    lead_2.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    _tc3, wait3 = start(lead_2, [GITHUB, "cli:google"], purpose="check both")
    await pause_turn(lead_2, wait3)
    run2 = the_run(lead_2)
    old_id2 = lead_2.id
    access_runtime.withdraw_waiting_requests(lead_2, "task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    reconciled2, _ = tool_setup_run_runtime.reconcile_setup_run(lead_2, run2, update_agent_id=False)
    assert run_repository(lead_2).save(tool_setup_run_runtime.settle(reconciled2)).status == RUN_STOPPED

    _grant_read(lead_2, "grant-f3-all-gh", GITHUB)
    _grant_read(lead_2, "grant-f3-all-google", "cli:google")
    clear_human_interaction_blocker(lead_2.task_manager, "task-lead")
    lead_2.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    lead_2.id = f"{old_id2}-new-holder"

    ready = call(lead_2, [GITHUB, "cli:google"], ToolCall("tu-f3-ready", "set_up_tools"), purpose="check both")
    assert ready["status"] == "ready"
    wf2_svc = workflow_service_for(lead_2)
    wf2 = wf2_svc.repository.get(run2.workflow_id)
    assert wf2 is not None
    assert wf2.step("access_github").state is WorkflowStepState.OMITTED
    assert wf2.step("access_google").state is WorkflowStepState.OMITTED
    assert wf2.incomplete_dependencies(wf2.step(WORK_STEP_ID)) == []
    assert wf2_svc.progress(wf2, WorkflowProgressV2(step_id=WORK_STEP_ID, state="running", summary="Go")).step(
        WORK_STEP_ID
    ).state is WorkflowStepState.RUNNING


@pytest.mark.asyncio
@pytest.mark.parametrize("prior_stopped", [False, True])
async def test_f4_set_up_tools_transient_link_failure_transfers_and_relinks_step_on_custody_move(
    tmp_path: Path, monkeypatch, prior_stopped: bool
) -> None:
    """F4 (probe 5): one transient link_request failure during _ask_for_access after a custody move still
    transfers the step (waiting or stopped prior) and relinks R3 instead of omitting the live access step."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON
    from custom_agents import tool_setup_run_runtime
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import PIECE_ACCESS, RUN_STOPPED, WORK_STEP_ID
    from custom_messages.contracts.access_workflow_v2 import WorkflowProgressV2, WorkflowStepState

    lead = lead_agent(tmp_path / f"f4_{prior_stopped}")
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {
            GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"},
            "cli:google": {"sign_in": {"state": "signed_in", "account": "me@example.test"}, "team_sign_in_app": "configured"},
        },
    )
    _tc1, wait1 = start(lead, [GITHUB, "cli:google"], purpose="check both")
    await pause_turn(lead, wait1)
    run1 = the_run(lead)
    assert run1.workflow_id is not None

    old_id = lead.id
    access_runtime.withdraw_waiting_requests(lead, "task-lead", why=CUSTODY_MOVE_WITHDRAWAL_REASON)
    if prior_stopped:
        reconciled, _ = tool_setup_run_runtime.reconcile_setup_run(lead, run1, update_agent_id=False)
        assert run_repository(lead).save(tool_setup_run_runtime.settle(reconciled)).status == RUN_STOPPED
    clear_human_interaction_blocker(lead.task_manager, "task-lead")
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    lead.id = f"{old_id}-new-holder"

    wf_svc = workflow_service_for(lead)
    orig_link = wf_svc.link_request
    failed_once = {"done": False}

    def _flaky_link(req, *, context_id):
        if req.target.id == GITHUB and not failed_once["done"]:
            failed_once["done"] = True
            raise RuntimeError("transient link failure")
        return orig_link(req, context_id=context_id)

    monkeypatch.setattr(wf_svc, "link_request", _flaky_link)
    _tc2, wait2 = start(lead, [GITHUB, "cli:google"], purpose="check both")
    assert failed_once["done"] is True

    runs = run_repository(lead).for_task(team_id=TEAM, task_id="task-lead")
    run2 = next(r for r in runs if r.run_id != run1.run_id)
    gh_piece = next(p for p in run2.pieces if p.tool_id == GITHUB and p.kind == PIECE_ACCESS)
    assert gh_piece.workflow_step_id == "access_github"
    assert gh_piece.request_id is not None

    wf_mid = wf_svc.repository.get(run1.workflow_id)
    assert wf_mid is not None
    assert wf_mid.step("access_github").state is WorkflowStepState.WAITING
    assert wf_mid.step("access_github").superseded is False
    assert wf_mid.step("access_github").request_ids == (gh_piece.request_id,)

    await pause_turn(lead, wait2)
    for req in store(lead).list_requests(TEAM, status=AccessRequestStatus.WAITING):
        await decide(lead, req.request_id, AccessReviewChoice.APPROVE)
    assert resumed_outcome(lead)["status"] == "ready"
    wf_done = wf_svc.repository.get(run1.workflow_id)
    assert wf_done is not None
    assert wf_done.step("access_github").state is WorkflowStepState.COMPLETE
    assert wf_done.step("access_google").state is WorkflowStepState.COMPLETE
    assert wf_svc.progress(wf_done, WorkflowProgressV2(step_id=WORK_STEP_ID, state="running", summary="Go")).step(
        WORK_STEP_ID
    ).state is WorkflowStepState.RUNNING


@pytest.mark.asyncio
async def test_c15_setup_run_recovery_advance_skips_not_resumed_warning_and_checks_custody_once(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """C15: advancing a waiting run on recovery checks custody once and never logs why=not_resumed."""

    import logging

    from custom_agents import task_custody, tool_setup_run_runtime
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import RUN_WAITING
    from tests.access_workflow_support import OWNER
    from tests.tool_setup_run_support import people_side

    lead = lead_agent(tmp_path / "c15")
    lead.task_manager.get_next_task_to_process()
    lead.task_manager.update_main_task_state("task-lead", ProgressState.IN_PROGRESS, datetime.now().isoformat())
    broker_states(
        monkeypatch,
        {GITHUB: {"sign_in": {"state": "signed_in", "account": "octocat"}, "team_sign_in_app": "not_needed"}},
    )
    _tc, wait = start(lead, [GITHUB], purpose="read github")
    await pause_turn(lead, wait)
    run = the_run(lead)
    assert run.status == RUN_WAITING
    reqs = store(lead).list_requests(TEAM, status=AccessRequestStatus.WAITING)
    assert len(reqs) == 1
    # Decide in the access store without triggering on_access_decided so recovery must reconcile and advance.
    people_side(lead).decide(reqs[0].request_id, OWNER, AccessReviewChoice.APPROVE)
    assert run_repository(lead).get(run.run_id).status == RUN_WAITING

    real_holds = task_custody.holds_task_custody
    custody_calls = {"n": 0}

    def _counting_holds(agent_arg, task_id_arg):
        custody_calls["n"] += 1
        return real_holds(agent_arg, task_id_arg)

    monkeypatch.setattr(task_custody, "holds_task_custody", _counting_holds)
    with caplog.at_level(logging.WARNING, logger="custom_agents.tool_setup_run_runtime"):
        resumed = await tool_setup_run_runtime.resume_ended_setup_runs(lead, now=10_000.0, at_start=True)

    assert resumed == 1
    assert custody_calls["n"] == 1
    assert any("event=tool_setup_run_advanced_on_recovery" in rec.message for rec in caplog.records)
    assert not any("why=not_resumed" in rec.message for rec in caplog.records)
