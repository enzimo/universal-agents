"""Atomic single-use enforcement for one-time grants under durable waits (SQLite and PostgreSQL).

Under durable waits, no tool call is ever re-entered in-process by Strands:
each call is decided once. One-time grants are consumed atomically via a single
guarded ``UPDATE access_grants SET uses_remaining = uses_remaining - 1 WHERE
status = 'active' AND uses_remaining > 0`` so concurrent callers, sibling calls,
repeated tool-use ids, and post-restart calls can never share a single use.

For ``apply_change`` (``fn:changes``), Call 1 may only submit an Inbox approval
request and pause on a durable wait, while Call 2 applies the approved change on
a fresh turn (potentially after a restart). ``AccessDecisionHook`` checks
``fn:changes`` without consuming on entry so the one-time grant survives the
approval wait and restarts, and ``apply_change`` atomically consumes the grant
immediately before claiming the approval and calling ``adapter.apply``.

Real pieces: Cedar, the access store (SQLite; PostgreSQL with
``LIVE_TEST_POSTGRES_DSN``), ``AccessService``, ``AccessRequests``,
``AccessDecisionHook``, ``ChangesFirstToolExecutor``, ``DurableWaitStopHook``,
and ``custom_tools.providers.changes.apply_change``. Only the model is scripted.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands import Agent, tool
from strands.models.model import Model
from strands.types.tools import ToolContext

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.changes import ChangeApproval, ChangeProposalV1
from access_control.decisions import AccessService
from access_control.entities import AgentPrincipal, PersonPrincipal
from access_control.requests import AccessReviewChoice
from custom_agents import access_runtime, change_approvals
from custom_agents.access_runtime import AccessDecisionHook
from custom_agents.default_tools import builtin_tool_catalog
from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor, DurableWaitStopHook
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestKind,
    AccessRequestStatus,
    AccessRequestV1,
    ChangeApprovalMode,
    ClassificationSource,
    GrantKind,
    GrantLifetime,
    GrantV1,
    OperationResolutionV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_tools.providers import changes as changes_provider
from custom_tools.providers.changes import apply_change as real_apply_change
from custom_tools.runtime_context import (
    TOOL_SETUP_RUN_KIND,
    pending_durable_wait,
    request_durable_wait,
    set_agent_ref,
    task_work,
)
from storage.access_repository import AccessRepository, AccessStoreConflict, ChangeClaimConflict
from storage.config import resolve_storage_settings
from tests.broker_access_support import context_signer, context_verify_keys

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-1"
OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
NOW = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
WORKER_TYPE = "WebResearchAgent"
WORKER_ID = f"agent-{WORKER_TYPE}"
TOOL_IDS = {
    "set_up_tools": "fn:tool_setup",
    "apply_change": "fn:changes",
    "list_execution_profiles": "fn:execution_control",
}

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

RAN: list[str] = []


@tool(context=True)
def set_up_tools(tool_context: ToolContext) -> str:
    """Scripted single-call pausing tool backed by fn:tool_setup."""
    call = tool_context.tool_use["toolUseId"]
    RAN.append(f"set_up_tools:{call}")
    request_durable_wait(
        kind=TOOL_SETUP_RUN_KIND,
        wait_id=f"run-{call}",
        reason={"kind": TOOL_SETUP_RUN_KIND, "run_id": f"run-{call}"},
        tool_name="set_up_tools",
        tool_use_id=call,
    )
    return json.dumps({"status": "waiting", "run_id": f"run-{call}"})


@tool(context=True)
def list_execution_profiles(tool_context: ToolContext) -> str:
    """Scripted non-pausing, non-mutating catalog tool backed by fn:execution_control."""
    call = tool_context.tool_use["toolUseId"]
    RAN.append(f"list_execution_profiles:{call}")
    return json.dumps({"status": "ok", "call": call})


class ScriptedModel(Model):
    """Asks for the given (tool_name, tool_use_id, input_dict) calls per model step, then answers."""

    def __init__(self, steps: list[list[tuple[str, str, dict[str, Any]]]]) -> None:
        self.steps = steps
        self.step = 0

    def update_config(self, **config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        raise AssertionError("No structured output call expected")
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.step += 1
        yield {"messageStart": {"role": "assistant"}}
        if self.step <= len(self.steps):
            for function, call, payload in self.steps[self.step - 1]:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": call, "name": function}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(payload)}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}}
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.fixture
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    access_runtime._runtime_access.cache_clear()


def worker(storage: Any) -> SimpleNamespace:
    """A worker running one task for OWNER, with the task's signed context."""

    signed = context_signer().issue(team_id=TEAM, person_id=OWNER.person_id, person_roles=OWNER.roles)
    meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed), conversation_id="conv-1")
    task_manager = SimpleNamespace(
        storage_settings=storage,
        current_task_id="task-1",
        get_task_info=lambda _task_id: SimpleNamespace(
            task=SimpleNamespace(task_id="task-1"),
            meta=meta,
        ),
        add_task_terminal_callback=lambda _callback: None,
        add_task_release_callback=lambda _callback: None,
    )
    return SimpleNamespace(
        id=WORKER_ID,
        named_agent_type=WORKER_TYPE,
        team_id=TEAM,
        is_team_lead=False,
        access_role="worker",
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=task_manager,
        instance_root=None,
        work_id=signed.context.context_id,
    )


def strands_agent(
    ua_agent: SimpleNamespace,
    steps: list[list[tuple[str, str, dict[str, Any]]]],
    *,
    tools: list[Any] | None = None,
) -> Agent:
    catalog = builtin_tool_catalog()
    return Agent(
        model=ScriptedModel(steps),
        tools=tools if tools is not None else [set_up_tools, real_apply_change, list_execution_profiles],
        callback_handler=None,
        hooks=[AccessDecisionHook(ua_agent), DurableWaitStopHook()],
        tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_turn_of=catalog.pauses_turn),
    )


def give_one_use(
    storage: Any,
    ua_agent: SimpleNamespace,
    function: str,
    *,
    tool_id: str | None = None,
    level: AccessLevel = AccessLevel.WRITE,
) -> GrantV1:
    """The person gives the worker's task one use of the tool behind ``function`` (or ``tool_id``)."""

    service = AccessService(
        store=AccessRepository(storage), catalog=load_catalog(None), cedar=CedarAccessClient(binary=str(BINARY)), team_id=TEAM
    )
    try:
        return service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id or TOOL_IDS[function]),
                level=level,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=ua_agent.work_id,
                uses_remaining=1,
                for_person_id=OWNER.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=datetime.now(timezone.utc),
            ),
        )
    finally:
        service.cedar.close()


def step_results(agent: Agent) -> list[dict[str, Mapping[str, Any]]]:
    """The tool results the model saw, one map per model step, by tool use id."""

    steps = []
    for message in agent.messages:
        found = {block["toolResult"]["toolUseId"]: block["toolResult"] for block in message["content"] if "toolResult" in block}
        if found:
            steps.append(found)
    return steps


def uses_taken(storage: Any, grant: GrantV1) -> int:
    return [event.kind for event in AccessRepository(storage).events(TEAM, grant_id=grant.grant_id)].count(
        "grant_consumed"
    )


def refused(result: Mapping[str, Any]) -> bool:
    if result["status"] != "error":
        return False
    try:
        return json.loads(result["content"][0]["text"]).get("status") == "access_denied"
    except (ValueError, AttributeError):
        return False


class _RecordingChangeAdapter:
    """Minimal ChangeAdapter recording apply calls for C07 / A1 / A7 tests."""

    def __init__(
        self,
        change_id: str,
        *,
        plan_digest: str = "sha256:plan-v1",
        kind: str = "runtime_settings",
    ) -> None:
        self.change_id = change_id
        self.plan_digest = plan_digest
        self.kind = kind
        self.applied: list[ChangeApproval] = []

    def describe(self, _agent: Any, change_id: str) -> ChangeProposalV1:
        assert change_id == self.change_id
        return ChangeProposalV1(
            kind=self.kind,
            change_id=self.change_id,
            plan_digest=self.plan_digest,
            title=f"Apply {self.kind}",
            summary=f"Apply staged {self.kind} plan.",
            effect=(f"Apply {self.kind}",),
            agreement_required=True,
        )

    def apply(self, _agent: Any, change_id: str, approval: ChangeApproval) -> dict[str, Any]:
        assert change_id == self.change_id
        self.applied.append(approval)
        return {"status": "applied", "change_id": change_id}


# -- single-use enforcement for single-call pausing tools ------------------------------------------


@pytest.mark.parametrize("later_call", ["call-2", "call-1"])
def test_one_time_grant_allows_one_call_and_refuses_later_turn_calls(storage, later_call: str) -> None:
    RAN.clear()
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "set_up_tools")

    # Turn 1 spends the one-time grant and pauses on a durable wait.
    agent1 = strands_agent(ua_agent, [[("set_up_tools", "call-1", {})]])
    with task_work("task-1"):
        asyncio.run(agent1.invoke_async("go"))
        wait_req = pending_durable_wait()
    assert wait_req is not None and wait_req.wait_id == "run-call-1"
    assert RAN == ["set_up_tools:call-1"]
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 0
    assert uses_taken(storage, grant) == 1

    # Turn 2 tries to call set_up_tools again (even with a repeated toolUseId) -> refused.
    agent2 = strands_agent(ua_agent, [[("set_up_tools", later_call, {})]])
    with task_work("task-1"):
        asyncio.run(agent2.invoke_async("continue"))
        assert pending_durable_wait() is None
    [[result]] = [list(step.values()) for step in step_results(agent2)]
    assert refused(result), result
    assert RAN == ["set_up_tools:call-1"]
    assert uses_taken(storage, grant) == 1


def test_sibling_non_pausing_calls_in_same_step_cannot_share_one_time_grant(storage) -> None:
    """Three sibling non-pausing calls in one step: exactly one succeeds, two are access-refused, one use taken."""

    RAN.clear()
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "list_execution_profiles")
    agent = strands_agent(
        ua_agent,
        [
            [
                ("list_execution_profiles", "call-a", {}),
                ("list_execution_profiles", "call-b", {}),
                ("list_execution_profiles", "call-c", {}),
            ]
        ],
    )

    with task_work("task-1"):
        asyncio.run(agent.invoke_async("List execution profiles three times in one step."))

    [first_step] = step_results(agent)
    successes = [cid for cid, res in first_step.items() if res["status"] == "success"]
    refusals = [cid for cid, res in first_step.items() if refused(res)]
    assert len(successes) == 1, first_step
    assert len(refusals) == 2, first_step
    assert len(RAN) == 1 and RAN[0] == f"list_execution_profiles:{successes[0]}"
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 0
    assert uses_taken(storage, grant) == 1


def test_sibling_call_after_pausing_tool_is_skipped_and_takes_no_use(storage) -> None:
    """A second call after a pausing tool in the same step is skipped by ChangesFirstToolExecutor."""

    RAN.clear()
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "set_up_tools")
    agent = strands_agent(
        ua_agent,
        [[("set_up_tools", "call-a", {}), ("set_up_tools", "call-b", {})]],
    )

    with task_work("task-1"):
        asyncio.run(agent.invoke_async("go"))
        wait_req = pending_durable_wait()

    assert wait_req is not None and wait_req.wait_id == "run-call-a"
    assert RAN == ["set_up_tools:call-a"]
    [first_step] = step_results(agent)
    assert first_step["call-a"]["status"] == "success", first_step["call-a"]
    assert first_step["call-b"]["status"] == "error", first_step["call-b"]
    skip_text = " ".join(block.get("text", "") for block in first_step["call-b"]["content"])
    assert "Not run: the turn paused" in skip_text
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 0
    assert uses_taken(storage, grant) == 1


def test_after_restart_fresh_turn_cannot_reuse_spent_one_time_grant(storage) -> None:
    RAN.clear()
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "set_up_tools")
    agent1 = strands_agent(ua_agent, [[("set_up_tools", "call-1", {})]])
    with task_work("task-1"):
        asyncio.run(agent1.invoke_async("go"))
        assert pending_durable_wait() is not None

    # Simulate process restart: clear cached runtime access service and build a fresh Strands agent.
    access_runtime._runtime_access.cache_clear()
    fresh = strands_agent(ua_agent, [[("set_up_tools", "call-1", {})]])
    with task_work("task-1"):
        asyncio.run(fresh.invoke_async("Continue the task."))
        assert pending_durable_wait() is None

    [[result]] = [list(step.values()) for step in step_results(fresh)]
    assert refused(result), result
    assert RAN == ["set_up_tools:call-1"]
    assert uses_taken(storage, grant) == 1


# -- apply_change preserves one-time fn:changes grant across Inbox approval wait and restarts ------


def test_apply_change_preserves_one_time_grant_across_approval_wait_and_restart_then_consumes_once(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "apply_change")
    adapter = _RecordingChangeAdapter("chg-once-1")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    # Turn 1: apply_change submits an Inbox request and pauses on a durable wait.
    # The one-time fn:changes grant is checked without being consumed.
    agent1 = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-once-1", "reason": "Apply update"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent1.invoke_async("Apply chg-once-1."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)

    assert wait_req is not None and wait_req.kind == "access_request"
    assert adapter.applied == []
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 1
    assert uses_taken(storage, grant) == 0

    # Owner approves in the Inbox, then the agent process restarts before Turn 2.
    access_runtime.runtime_requests(ua_agent).decide(
        wait_req.wait_id, OWNER, AccessReviewChoice.APPROVE, note="Looks good."
    )
    access_runtime._runtime_access.cache_clear()

    # Turn 2 (after restart): fresh Strands agent calls apply_change -> consumes the one-time grant
    # atomically right before adapter.apply and succeeds once.
    agent2 = strands_agent(
        ua_agent,
        [[("apply_change", "call-2", {"change_id": "chg-once-1", "reason": "Apply approved update"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent2.invoke_async("Approval granted; apply chg-once-1."))
            assert pending_durable_wait() is None
    finally:
        set_agent_ref(None)

    assert len(adapter.applied) == 1
    assert adapter.applied[0].request_id == wait_req.wait_id
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 0
    assert uses_taken(storage, grant) == 1

    # Turn 3: a subsequent apply_change call is refused because the one-time grant is spent.
    agent3 = strands_agent(
        ua_agent,
        [[("apply_change", "call-3", {"change_id": "chg-once-1", "reason": "Try again"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent3.invoke_async("Try applying again."))
    finally:
        set_agent_ref(None)

    [[result3]] = [list(step.values()) for step in step_results(agent3)]
    assert refused(result3), result3
    assert len(adapter.applied) == 1
    assert uses_taken(storage, grant) == 1


def test_apply_change_refuses_after_approval_when_one_time_grant_was_revoked_during_wait(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "apply_change")
    adapter = _RecordingChangeAdapter("chg-revoked-1")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    agent1 = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-revoked-1", "reason": "Apply update"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent1.invoke_async("Apply chg-revoked-1."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)
    assert wait_req is not None

    # Owner approves the change request, then revokes the worker's one-time fn:changes grant.
    access_runtime.runtime_requests(ua_agent).decide(
        wait_req.wait_id, OWNER, AccessReviewChoice.APPROVE, note="Approved."
    )
    AccessRepository(storage).revoke(
        grant.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW
    )
    access_runtime._runtime_access.cache_clear()

    agent2 = strands_agent(
        ua_agent,
        [[("apply_change", "call-2", {"change_id": "chg-revoked-1", "reason": "Apply approved"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent2.invoke_async("Continue."))
    finally:
        set_agent_ref(None)

    [[result2]] = [list(step.values()) for step in step_results(agent2)]
    assert refused(result2), result2
    assert adapter.applied == []
    assert uses_taken(storage, grant) == 0


def test_apply_change_immediate_held_access_consumes_one_time_grant_once(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F13 / A1: real submit_change held_access consumes one-time fn:changes and target grant once together."""

    ua_agent = worker(storage)
    changes_grant = give_one_use(storage, ua_agent, "apply_change")
    skill_grant = give_one_use(storage, ua_agent, "apply_change", tool_id="fn:team_skills", level=AccessLevel.FULL)
    adapter = _RecordingChangeAdapter("chg-held-1", kind="team_skill_install")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    agent = strands_agent(
        ua_agent,
        [
            [("apply_change", "call-1", {"change_id": "chg-held-1", "reason": "Immediate apply"})],
            [("apply_change", "call-2", {"change_id": "chg-held-1", "reason": "Second apply"})],
        ],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent.invoke_async("Apply chg-held-1 twice."))
    finally:
        set_agent_ref(None)

    first_step, second_step = step_results(agent)
    assert first_step["call-1"]["status"] == "success", first_step["call-1"]
    assert refused(second_step["call-2"]), second_step["call-2"]
    assert len(adapter.applied) == 1
    assert AccessRepository(storage).get(changes_grant.grant_id).uses_remaining == 0
    assert AccessRepository(storage).get(skill_grant.grant_id).uses_remaining == 0
    assert uses_taken(storage, changes_grant) == 1
    assert uses_taken(storage, skill_grant) == 1


def _spend_operation_from_second_service(
    storage: Any, ua_agent: SimpleNamespace, resolution: OperationResolutionV1
) -> None:
    """Spend one operation's one-time grant from a separate AccessService instance."""

    service = AccessService(
        store=AccessRepository(storage),
        catalog=load_catalog(None),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
    )
    try:
        decision = service.decide(
            agent=access_runtime.agent_principal(ua_agent),
            person=OWNER,
            resolution=resolution,
            task_id=ua_agent.work_id,
            consume=True,
            hand_on_for_task=True,
        )
        assert decision.allowed, decision
    finally:
        service.cedar.close()


def _spend_changes_grant_from_second_service(storage: Any, ua_agent: SimpleNamespace) -> None:
    """Spend the worker's one-time fn:changes grant from a separate AccessService instance."""

    _spend_operation_from_second_service(storage, ua_agent, load_catalog(None).resolve_function("apply_change", {}))


def test_apply_change_refuses_when_one_time_grant_spent_between_hook_and_apply(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Approved branch: if another caller spends the one-time grant after the hook check, apply_change refuses cleanly."""

    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "apply_change")
    adapter = _RecordingChangeAdapter("chg-race-1")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    # Call 1 submits and pauses durably.
    agent1 = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-race-1", "reason": "Apply change"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent1.invoke_async("Apply chg-race-1."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)
    assert wait_req is not None

    access_runtime.runtime_requests(ua_agent).decide(
        wait_req.wait_id, OWNER, AccessReviewChoice.APPROVE, note="Approved with reviewer note."
    )

    # On Call 2, hook check (consume=False) passes; then a competing caller spends the grant before _consume_changes_and_claim.
    original_describe = adapter.describe

    def racing_describe(agent: Any, change_id: str) -> ChangeProposalV1:
        _spend_changes_grant_from_second_service(storage, ua_agent)
        return original_describe(agent, change_id)

    monkeypatch.setattr(adapter, "describe", racing_describe)

    agent2 = strands_agent(
        ua_agent,
        [[("apply_change", "call-2", {"change_id": "chg-race-1", "reason": "Apply approved"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent2.invoke_async("Continue."))
    finally:
        set_agent_ref(None)

    [[result2]] = [list(step.values()) for step in step_results(agent2)]
    assert result2["status"] == "error", result2
    body = json.loads(result2["content"][0]["text"])
    assert body["status"] == "access_denied", body
    assert body["note"] == "Approved with reviewer note."
    assert adapter.applied == []
    stored_req = AccessRepository(storage).get_request(wait_req.wait_id)
    assert stored_req is not None
    assert stored_req.status is AccessRequestStatus.GRANTED
    assert stored_req.applied_at_utc is None
    assert uses_taken(storage, grant) == 1


@pytest.mark.parametrize("spent_first", ["fn:changes", "fn:team_skills", "fn:model_choice"])
def test_apply_change_held_access_race_refuses_on_changes_and_falls_back_to_inbox_on_target(
    storage, monkeypatch: pytest.MonkeyPatch, spent_first: str
) -> None:
    """F13 / A3 / F5: a race spending fn:changes refuses without burning the target; spending the target falls back to Inbox."""

    ua_agent = worker(storage)
    changes_grant = give_one_use(storage, ua_agent, "apply_change")
    if spent_first == "fn:model_choice":
        target_tool = "fn:model_choice"
        change_kind = "model_choice"
        target_level = AccessLevel.WRITE
    else:
        target_tool = "fn:team_skills"
        change_kind = "team_skill_install"
        target_level = AccessLevel.FULL
    target_grant = give_one_use(storage, ua_agent, "apply_change", tool_id=target_tool, level=target_level)
    adapter = _RecordingChangeAdapter("chg-held-race-1", kind=change_kind)
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    if spent_first == "fn:changes":
        original_describe = adapter.describe

        def racing_describe(agent: Any, change_id: str) -> ChangeProposalV1:
            _spend_changes_grant_from_second_service(storage, ua_agent)
            return original_describe(agent, change_id)

        monkeypatch.setattr(adapter, "describe", racing_describe)
    else:
        target_res = load_catalog(None).resolve_change(change_kind)
        assert target_res is not None
        real_consume = changes_provider._consume_held_change_access

        def racing_consume(agent: Any, proposal: ChangeProposalV1) -> Any:
            _spend_operation_from_second_service(storage, ua_agent, target_res)
            return real_consume(agent, proposal)

        monkeypatch.setattr(changes_provider, "_consume_held_change_access", racing_consume)

    agent = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-held-race-1", "reason": "Immediate apply"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent.invoke_async("Apply chg-held-race-1."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)

    [[result]] = [list(step.values()) for step in step_results(agent)]
    body = json.loads(result["content"][0]["text"])
    assert adapter.applied == []
    if spent_first == "fn:changes":
        assert result["status"] == "error", result
        assert body["status"] == "access_denied", body
        assert wait_req is None
        assert uses_taken(storage, changes_grant) == 1
        assert AccessRepository(storage).get(target_grant.grant_id).uses_remaining == 1
        assert uses_taken(storage, target_grant) == 0
    else:
        # F5: target one-time grant lost the race while fn:changes is still held -> open Inbox request.
        assert result["status"] == "success", result
        assert body["status"] == "waiting", body
        assert wait_req is not None and wait_req.wait_id == body["request_id"]
        assert uses_taken(storage, target_grant) == 1
        assert AccessRepository(storage).get(changes_grant.grant_id).uses_remaining == 1
        assert uses_taken(storage, changes_grant) == 0

        # Approving the fallback Inbox request applies the change once and consumes fn:changes.
        access_runtime.runtime_requests(ua_agent).decide(
            wait_req.wait_id, OWNER, AccessReviewChoice.APPROVE, note="Approved after race."
        )
        agent2 = strands_agent(
            ua_agent,
            [[("apply_change", "call-2", {"change_id": "chg-held-race-1", "reason": "Apply approved"})]],
        )
        set_agent_ref(ua_agent)
        try:
            with task_work("task-1"):
                asyncio.run(agent2.invoke_async("Continue."))
        finally:
            set_agent_ref(None)
        assert len(adapter.applied) == 1
        assert adapter.applied[0].mode is ChangeApprovalMode.PERSON_APPROVAL
        assert AccessRepository(storage).get(changes_grant.grant_id).uses_remaining == 0


def test_apply_change_held_access_refuses_without_inbox_fallback_when_target_is_blocked(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5: a block added on the change target between holds() and apply must refuse, never open an Inbox review."""

    ua_agent = worker(storage)
    changes_grant = give_one_use(storage, ua_agent, "apply_change")
    give_one_use(storage, ua_agent, "apply_change", tool_id="fn:team_skills", level=AccessLevel.FULL)
    adapter = _RecordingChangeAdapter("chg-held-block-1", kind="team_skill_install")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    real_consume = changes_provider._consume_held_change_access

    def block_before_consume(agent: Any, proposal: ChangeProposalV1) -> Any:
        svc = access_runtime.runtime_access(agent).service
        assert svc is not None
        svc.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{ua_agent.named_agent_type}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:team_skills"),
                level=AccessLevel.FULL,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=svc.clock(),
            ),
        )
        return real_consume(agent, proposal)

    monkeypatch.setattr(changes_provider, "_consume_held_change_access", block_before_consume)

    agent = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-held-block-1", "reason": "Blocked apply"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent.invoke_async("Apply chg-held-block-1."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)

    [[result]] = [list(step.values()) for step in step_results(agent)]
    assert result["status"] == "error", result
    body = json.loads(result["content"][0]["text"])
    assert body["status"] == "access_denied", body
    assert wait_req is None
    assert adapter.applied == []
    assert AccessRepository(storage).get(changes_grant.grant_id).uses_remaining == 1


def test_apply_approved_rolls_back_grant_and_approval_on_mid_transaction_failure_and_retries_once(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A7: a failure between consuming fn:changes and claiming the approved change rolls back both; retry applies once."""

    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "apply_change")
    adapter = _RecordingChangeAdapter("chg-claim-gap-1")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    # Turn 1 submits and pauses durably.
    agent1 = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-claim-gap-1", "reason": "Apply update"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent1.invoke_async("Apply chg-claim-gap-1."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)
    assert wait_req is not None

    access_runtime.runtime_requests(ua_agent).decide(
        wait_req.wait_id, OWNER, AccessReviewChoice.APPROVE, note="Approved once."
    )

    # Turn 2: simulate a crash inside the single transaction after the grant UPDATE and before the claim UPDATE.
    runtime_service = access_runtime.runtime_access(ua_agent).service
    assert runtime_service is not None
    with monkeypatch.context() as patch:
        def crash_at_claim(_conn: Any, _claimed: AccessRequestV1) -> None:
            raise RuntimeError("simulated crash between consume and claim")

        patch.setattr(runtime_service.store, "_apply_claim_in", crash_at_claim)
        agent2 = strands_agent(
            ua_agent,
            [[("apply_change", "call-2", {"change_id": "chg-claim-gap-1", "reason": "Apply approved"})]],
        )
        set_agent_ref(ua_agent)
        try:
            with task_work("task-1"):
                asyncio.run(agent2.invoke_async("Apply approved change."))
        finally:
            set_agent_ref(None)

    [[result2]] = [list(step.values()) for step in step_results(agent2)]
    assert result2["status"] == "error", result2
    body2 = json.loads(result2["content"][0]["text"])
    assert body2["status"] == "refused", body2
    assert "simulated crash between consume and claim" in body2["reason"]
    assert adapter.applied == []
    # Both the one-time fn:changes grant AND the approved change remain untouched.
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 1
    assert uses_taken(storage, grant) == 0
    stored_after_crash = AccessRepository(storage).get_request(wait_req.wait_id)
    assert stored_after_crash is not None and stored_after_crash.applied_at_utc is None

    # Turn 3 (retry): applies once, spending the grant and claiming the approval together.
    agent3 = strands_agent(
        ua_agent,
        [[("apply_change", "call-3", {"change_id": "chg-claim-gap-1", "reason": "Retry approved"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent3.invoke_async("Retry applying approved change."))
    finally:
        set_agent_ref(None)

    [[result3]] = [list(step.values()) for step in step_results(agent3)]
    assert result3["status"] == "success", result3
    assert len(adapter.applied) == 1
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 0
    assert uses_taken(storage, grant) == 1
    stored_after_retry = AccessRepository(storage).get_request(wait_req.wait_id)
    assert stored_after_retry is not None and stored_after_retry.applied_at_utc is not None


def test_apply_approved_already_claimed_refuses_without_consuming_one_time_grant(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A7: if the approved change is already claimed, _apply_approved refuses without spending fn:changes."""

    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "apply_change")
    adapter = _RecordingChangeAdapter("chg-claimed-race-1")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    agent1 = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-claimed-race-1", "reason": "Apply update"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent1.invoke_async("Apply chg-claimed-race-1."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)
    assert wait_req is not None

    requests = access_runtime.runtime_requests(ua_agent)
    requests.decide(wait_req.wait_id, OWNER, AccessReviewChoice.APPROVE, note="Once only.")

    real_consume_and_claim = changes_provider._consume_changes_and_claim

    def claim_before_apply(
        agent: Any, change_id: str, request_id: str, *, note: str | None = None
    ) -> tuple[dict[str, Any] | None, AccessRequestV1 | None]:
        requests.claim_change(request_id)
        return real_consume_and_claim(agent, change_id, request_id, note=note)

    monkeypatch.setattr(changes_provider, "_consume_changes_and_claim", claim_before_apply)

    agent2 = strands_agent(
        ua_agent,
        [[("apply_change", "call-2", {"change_id": "chg-claimed-race-1", "reason": "Apply approved"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent2.invoke_async("Apply approved change."))
    finally:
        set_agent_ref(None)

    [[result2]] = [list(step.values()) for step in step_results(agent2)]
    assert result2["status"] == "error", result2
    body2 = json.loads(result2["content"][0]["text"])
    assert body2["status"] == "refused", body2
    assert adapter.applied == []
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 1
    assert uses_taken(storage, grant) == 0


def test_held_change_describe_refusal_keeps_grants_and_apply_refusal_spends_once(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C02 / A1: a describe-time refusal spends nothing; an adapter.apply refusal spends the grant once so the next call waits in the Inbox."""

    # 1. Refusal during describe (before _consume_held_change_access) leaves every grant intact.
    ua_agent = worker(storage)
    changes_grant = give_one_use(storage, ua_agent, "apply_change")
    skill_grant = give_one_use(storage, ua_agent, "apply_change", tool_id="fn:team_skills", level=AccessLevel.FULL)
    stale_adapter = _RecordingChangeAdapter("chg-stale-1", kind="team_skill_install")

    def stale_describe(_agent: Any, _change_id: str) -> ChangeProposalV1:
        raise ValueError("staged plan went stale")

    monkeypatch.setattr(stale_adapter, "describe", stale_describe)
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: stale_adapter)

    agent1 = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-stale-1", "reason": "Apply stale plan"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent1.invoke_async("Apply stale plan."))
    finally:
        set_agent_ref(None)

    [[res1]] = [list(step.values()) for step in step_results(agent1)]
    assert res1["status"] == "error", res1
    assert AccessRepository(storage).get(changes_grant.grant_id).uses_remaining == 1
    assert AccessRepository(storage).get(skill_grant.grant_id).uses_remaining == 1
    assert uses_taken(storage, changes_grant) == 0
    assert uses_taken(storage, skill_grant) == 0

    # 2. Refusal inside adapter.apply (after _consume_held_change_access) spends the target grant once,
    #    so a follow-up apply_change opens an Inbox request instead of applying at once.
    service = access_runtime.runtime_access(ua_agent).service
    assert service is not None
    service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:changes"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            task_id=ua_agent.work_id,
            for_person_id=OWNER.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=datetime.now(timezone.utc),
        ),
    )
    failing_adapter = _RecordingChangeAdapter("chg-fail-apply-1", kind="team_skill_install")
    next_adapter = _RecordingChangeAdapter("chg-after-fail-2", kind="team_skill_install")

    def fail_apply(_agent: Any, _change_id: str, _approval: ChangeApproval) -> dict[str, Any]:
        raise ValueError("skill artifact changed after scan")

    monkeypatch.setattr(failing_adapter, "apply", fail_apply)
    adapters = {"chg-fail-apply-1": failing_adapter, "chg-after-fail-2": next_adapter}
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapters[cid])

    agent2 = strands_agent(
        ua_agent,
        [[("apply_change", "call-2", {"change_id": "chg-fail-apply-1", "reason": "Apply failing plan"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent2.invoke_async("Apply failing plan."))
            assert pending_durable_wait() is None
    finally:
        set_agent_ref(None)

    [[res2]] = [list(step.values()) for step in step_results(agent2)]
    assert res2["status"] == "error", res2
    assert "skill artifact changed after scan" in res2["content"][0]["text"]
    assert AccessRepository(storage).get(skill_grant.grant_id).uses_remaining == 0
    assert uses_taken(storage, skill_grant) == 1

    # Next apply_change in the same request opens an Inbox request instead of applying at once.
    agent3 = strands_agent(
        ua_agent,
        [[("apply_change", "call-3", {"change_id": "chg-after-fail-2", "reason": "Retry with fresh plan"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent3.invoke_async("Apply fresh plan."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)

    assert wait_req is not None and wait_req.kind == "access_request"
    assert next_adapter.applied == []


def test_every_catalog_change_kind_resolves_identically_for_holds_and_held_consume(storage) -> None:
    """C04: submit_change's holds() check and decide_held_change share one catalog resolution for every change kind."""

    ua_agent = worker(storage)
    requests = access_runtime.runtime_requests(ua_agent)
    catalog = requests.service.catalog
    assert catalog.changes, "catalog must declare staged change kinds"
    for kind in sorted(catalog.changes):
        target, level = requests.change_target(kind)
        resolution = catalog.resolve_change(kind)
        assert resolution is not None
        assert target == TargetRefV1(kind=TargetKind.OPERATION, id=f"{resolution.tool_id}#{resolution.operation}")
        assert level is resolution.level
    assert catalog.resolve_change("unknown_change_kind") is None


def test_read_only_checks_never_consume_one_time_grants(storage) -> None:
    """A4: holds, may_hand_on_for_task, decide(..., consume=False), deferred decide_call(apply_change), and Inbox submit_change consume nothing."""

    ua_agent = worker(storage)
    changes_grant = give_one_use(storage, ua_agent, "apply_change")
    exec_grant = give_one_use(storage, ua_agent, "list_execution_profiles")
    service = access_runtime.runtime_access(ua_agent).service
    assert service is not None
    member = PersonPrincipal("member-readonly-1", TEAM, ("member",))
    # TeamArchitect holds a delegable lasting grant for member while member holds a one-time person grant:
    # may_hand_on_for_task must check both sides read-only without spending member's one-time grant or creating a task grant.
    service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:team_skills"),
            level=AccessLevel.FULL,
            delegation_depth=1,
            for_person_id=member.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=datetime.now(timezone.utc),
        ),
    )
    member_skill_grant = service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.USER, id=member.person_id),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:team_skills"),
            level=AccessLevel.FULL,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=ua_agent.work_id,
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=datetime.now(timezone.utc),
        ),
    )

    principal = access_runtime.agent_principal(ua_agent)
    exec_target = TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control")
    skill_target = TargetRefV1(kind=TargetKind.TOOL, id="fn:team_skills")
    exec_res = service.catalog.resolve_function("list_execution_profiles", {})

    assert service.holds(principal, exec_target, AccessLevel.READ, task_id=ua_agent.work_id, person_id=OWNER.person_id)
    assert service.decide(
        agent=principal, person=OWNER, resolution=exec_res, task_id=ua_agent.work_id, consume=False
    ).allowed
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            d_call = access_runtime.decide_call(ua_agent, "apply_change", {"change_id": "chg-readonly-1"})
            assert d_call is not None and d_call.allowed and d_call.consumed_grant_ids == ()
    finally:
        set_agent_ref(None)
    assert service.may_hand_on_for_task(principal, member, skill_target, AccessLevel.FULL, task_id=ua_agent.work_id)
    outcome = access_runtime.runtime_requests(ua_agent).submit_change(
        requester=access_runtime.replace(principal, work_id=ua_agent.work_id),
        person=member,
        proposal=_RecordingChangeAdapter("chg-readonly-1", kind="team_skill_install").describe(ua_agent, "chg-readonly-1"),
        reason="Read-only check",
        task_id="task-1",
    )
    assert not outcome.already_held and outcome.request is not None

    assert AccessRepository(storage).get(changes_grant.grant_id).uses_remaining == 1
    assert AccessRepository(storage).get(exec_grant.grant_id).uses_remaining == 1
    assert AccessRepository(storage).get(member_skill_grant.grant_id).uses_remaining == 1
    assert uses_taken(storage, changes_grant) == 0
    assert uses_taken(storage, exec_grant) == 0
    assert uses_taken(storage, member_skill_grant) == 0


def test_apply_approved_refuses_mismatched_plan_digest_without_consuming_grant(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct guard test: _apply_approved refuses a plan whose digest changed after approval without spending the grant."""

    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "apply_change")
    adapter = _RecordingChangeAdapter("chg-digest-1")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)

    agent1 = strands_agent(
        ua_agent,
        [[("apply_change", "call-1", {"change_id": "chg-digest-1", "reason": "Apply change"})]],
    )
    set_agent_ref(ua_agent)
    try:
        with task_work("task-1"):
            asyncio.run(agent1.invoke_async("Apply chg-digest-1."))
            wait_req = pending_durable_wait()
    finally:
        set_agent_ref(None)
    assert wait_req is not None

    requests = access_runtime.runtime_requests(ua_agent)
    approved = requests.decide(wait_req.wait_id, OWNER, AccessReviewChoice.APPROVE, note="Exact plan only.")
    tampered = adapter.describe(ua_agent, "chg-digest-1").model_copy(
        update={"plan_digest": "sha256:tampered"}
    )
    outcome = changes_provider._apply_approved(ua_agent, adapter, requests, approved, tampered)
    assert isinstance(outcome, dict)
    assert outcome["status"] == "refused"
    assert "changed after it was approved" in outcome["reason"]
    assert outcome["note"] == "Exact plan only."
    assert adapter.applied == []
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 1
    assert uses_taken(storage, grant) == 0


# -- the store and the access service, on SQLite and PostgreSQL ------------------------------------


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.postgres, pytest.mark.live, pytest.mark.integration]),
    ]
)
def store_settings(request: pytest.FixtureRequest, tmp_path: Path):
    if request.param == "sqlite":
        yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
        return
    from tests.test_access_store_postgres import postgres_storage

    with postgres_storage() as settings:
        yield settings


def decide_once(service: AccessService, work_id: str, *, consume: bool = True):
    return service.decide(
        agent=AgentPrincipal(WORKER_ID, WORKER_TYPE, "worker", TEAM, work_id=work_id),
        person=OWNER,
        resolution=service.catalog.resolve_function("apply_change", {}),
        task_id=work_id,
        consume=consume,
    )


def test_one_time_grant_is_single_use_across_reopened_store_and_revocation(store_settings) -> None:
    ua_agent = worker(store_settings)
    grant = give_one_use(store_settings, ua_agent, "apply_change")
    cedar = CedarAccessClient(binary=str(BINARY))
    try:
        service = AccessService(store=AccessRepository(store_settings), catalog=load_catalog(None), cedar=cedar, team_id=TEAM)

        # Checking without consuming keeps the single use intact.
        check_only = decide_once(service, ua_agent.work_id, consume=False)
        assert check_only.allowed and check_only.consumed_grant_ids == ()
        assert service.store.get(grant.grant_id).uses_remaining == 1

        # First consuming decision spends the grant; every subsequent decision is refused.
        first = decide_once(service, ua_agent.work_id, consume=True)
        assert first.allowed and first.consumed_grant_ids == (grant.grant_id,)
        assert not decide_once(service, ua_agent.work_id, consume=True).allowed
        assert not decide_once(service, ua_agent.work_id, consume=False).allowed

        reopened = AccessService(store=AccessRepository(store_settings), catalog=load_catalog(None), cedar=cedar, team_id=TEAM)
        assert not decide_once(reopened, ua_agent.work_id, consume=True).allowed
        assert reopened.store.get(grant.grant_id).uses_remaining == 0
        consumed = [e for e in reopened.store.events(TEAM, grant_id=grant.grant_id) if e.kind == "grant_consumed"]
        assert len(consumed) == 1
    finally:
        cedar.close()


def test_two_calls_decided_at_once_never_share_one_use(store_settings) -> None:
    ua_agent = worker(store_settings)
    grant = give_one_use(store_settings, ua_agent, "apply_change")
    start = threading.Barrier(2)
    allowed: dict[str, bool] = {}

    def decide(label: str) -> None:
        cedar = CedarAccessClient(binary=str(BINARY))
        try:
            service = AccessService(
                store=AccessRepository(store_settings), catalog=load_catalog(None), cedar=cedar, team_id=TEAM
            )
            start.wait()
            allowed[label] = decide_once(service, ua_agent.work_id, consume=True).allowed
        finally:
            cedar.close()

    threads = [threading.Thread(target=decide, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(allowed.values()) == [False, True]
    assert uses_taken(store_settings, grant) == 1


@pytest.mark.parametrize("revocation", ["revoke", "end-task"])
def test_revocation_after_eligibility_refuses_consumption(
    store_settings, monkeypatch: pytest.MonkeyPatch, revocation: str
) -> None:
    """A revocation committed before the consumption write lock refuses single-use consumption."""

    ua_agent = worker(store_settings)
    grant = give_one_use(store_settings, ua_agent, "apply_change")
    repo = AccessRepository(store_settings)
    other_writer = AccessRepository(store_settings)
    cedar = CedarAccessClient(binary=str(BINARY))
    try:
        service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEAM)
        consume_all = repo.consume_all

        def consume_after_revocation(grant_ids: Any, *, at: datetime) -> tuple[str, ...]:
            ids = tuple(grant_ids)
            assert ids == (grant.grant_id,)
            if revocation == "revoke":
                other_writer.revoke(
                    grant.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW
                )
            else:
                assert grant.grant_id in other_writer.end_task_grants(TEAM, [ua_agent.work_id], at=NOW)
            revoked_row = other_writer.get(grant.grant_id)
            assert revoked_row is not None and revoked_row.status.value == "revoked"
            return consume_all(ids, at=at)

        monkeypatch.setattr(repo, "consume_all", consume_after_revocation)
        result = decide_once(service, ua_agent.work_id, consume=True)

        assert not result.allowed
        assert not result.consumed_grant_ids
        assert uses_taken(store_settings, grant) == 0
    finally:
        cedar.close()


def _granted_change_request(request_id: str) -> AccessRequestV1:
    return AccessRequestV1(
        request_id=request_id,
        team_id=TEAM,
        kind=AccessRequestKind.CHANGE,
        change=ChangeProposalV1(
            change_id=f"chg_{request_id}",
            kind="team_skill_install",
            title="Install team skill",
            summary="Install a skill",
            plan_digest="sha256:plan",
            effect=("Installs skill",),
        ),
        requester_agent_id=WORKER_ID,
        requester_agent_type=WORKER_TYPE,
        person_id=OWNER.person_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:team_skills"),
        level=AccessLevel.WRITE,
        reason="Install skill",
        status=AccessRequestStatus.GRANTED,
        created_at_utc=NOW,
    )


def test_consume_all_succeeds_atomically_and_deduplicates(store_settings: Any) -> None:
    ua_agent = worker(store_settings)
    g1 = give_one_use(store_settings, ua_agent, "apply_change")
    g2 = give_one_use(store_settings, ua_agent, "set_up_tools")
    repo = AccessRepository(store_settings)

    version_before = repo.version(TEAM)
    assert repo.consume_all((), at=NOW) == ()
    assert repo.version(TEAM) == version_before

    consumed = repo.consume_all((g1.grant_id, g2.grant_id, g1.grant_id), at=NOW)
    assert consumed == (g1.grant_id, g2.grant_id)
    stored_g1 = repo.get(g1.grant_id)
    stored_g2 = repo.get(g2.grant_id)
    assert stored_g1 is not None and stored_g1.uses_remaining == 0
    assert stored_g2 is not None and stored_g2.uses_remaining == 0
    assert uses_taken(store_settings, g1) == 1
    assert uses_taken(store_settings, g2) == 1
    assert repo.version(TEAM) == version_before + 1


def test_consume_all_rolls_back_when_any_grant_is_spent_revoked_or_missing(store_settings: Any) -> None:
    ua_agent = worker(store_settings)
    g_fresh = give_one_use(store_settings, ua_agent, "apply_change")
    g_spent = give_one_use(store_settings, ua_agent, "set_up_tools")
    g_revoked = give_one_use(store_settings, ua_agent, "list_execution_profiles")
    repo = AccessRepository(store_settings)

    repo.consume_all((g_spent.grant_id,), at=NOW)
    repo.revoke(g_revoked.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)
    version_before = repo.version(TEAM)

    for bad_id in (g_spent.grant_id, g_revoked.grant_id, "missing_grant_id"):
        with pytest.raises(AccessStoreConflict):
            repo.consume_all((g_fresh.grant_id, bad_id), at=NOW)
        stored_fresh = repo.get(g_fresh.grant_id)
        assert stored_fresh is not None and stored_fresh.uses_remaining == 1
        assert uses_taken(store_settings, g_fresh) == 0
        assert repo.version(TEAM) == version_before

    # Even inside an outer joined write that catches the conflict and commits,
    # validation runs before any UPDATE so the first grant keeps its use.
    with repo._connect() as conn:
        conn.begin_write()
        with repo._joining(conn):
            with pytest.raises(AccessStoreConflict):
                repo.consume_all((g_fresh.grant_id, g_spent.grant_id), at=NOW)
        conn.commit()
    stored_fresh = repo.get(g_fresh.grant_id)
    assert stored_fresh is not None and stored_fresh.uses_remaining == 1
    assert uses_taken(store_settings, g_fresh) == 0
    assert repo.version(TEAM) == version_before


def test_consume_and_claim_change_is_atomic_and_retries_after_mid_transaction_failure(
    store_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    ua_agent = worker(store_settings)
    g1 = give_one_use(store_settings, ua_agent, "apply_change")
    g2 = give_one_use(store_settings, ua_agent, "set_up_tools")
    repo = AccessRepository(store_settings)
    req = _granted_change_request("access_req_atomic_1")
    repo.create_request(req)
    version_before = repo.version(TEAM)

    # Simulated failure right between consuming the grant and claiming the change
    # rolls back both tables completely.
    with monkeypatch.context() as patch:
        def fail_claim(_conn: Any, _claimed: AccessRequestV1) -> None:
            raise RuntimeError("simulated crash after consume")

        patch.setattr(repo, "_apply_claim_in", fail_claim)
        with pytest.raises(RuntimeError, match="simulated crash after consume"):
            repo.consume_and_claim_change((g1.grant_id,), req.request_id, at=NOW)

    stored_g1 = repo.get(g1.grant_id)
    assert stored_g1 is not None and stored_g1.uses_remaining == 1
    assert uses_taken(store_settings, g1) == 0
    assert repo.version(TEAM) == version_before
    stored_req = repo.get_request(req.request_id)
    assert stored_req is not None and stored_req.applied_at_utc is None

    # Retry succeeds once: consumes g1 and claims req atomically.
    claimed = repo.consume_and_claim_change((g1.grant_id,), req.request_id, at=NOW)
    assert claimed.applied_at_utc == NOW
    stored_g1 = repo.get(g1.grant_id)
    assert stored_g1 is not None and stored_g1.uses_remaining == 0
    assert uses_taken(store_settings, g1) == 1
    assert repo.version(TEAM) == version_before + 1

    # A second claim attempt raises ChangeClaimConflict without spending g2,
    # even inside an outer joined write that catches the error and commits.
    with repo._connect() as conn:
        conn.begin_write()
        with repo._joining(conn):
            with pytest.raises(ChangeClaimConflict):
                repo.consume_and_claim_change((g2.grant_id,), req.request_id, at=NOW)
        conn.commit()
    stored_g2 = repo.get(g2.grant_id)
    assert stored_g2 is not None and stored_g2.uses_remaining == 1
    assert uses_taken(store_settings, g2) == 0


def test_consume_and_claim_change_concurrent_race_allows_exactly_one(store_settings: Any) -> None:
    ua_agent = worker(store_settings)
    g1 = give_one_use(store_settings, ua_agent, "apply_change")
    repo = AccessRepository(store_settings)
    req = _granted_change_request("access_req_race_1")
    repo.create_request(req)

    start = threading.Barrier(2)
    outcomes: list[Any] = [None, None]

    def compete(idx: int) -> None:
        local = AccessRepository(store_settings)
        start.wait()
        try:
            outcomes[idx] = local.consume_and_claim_change((g1.grant_id,), req.request_id, at=NOW)
        except Exception as exc:  # noqa: BLE001 - asserted below
            outcomes[idx] = exc

    threads = [threading.Thread(target=compete, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(isinstance(o, AccessRequestV1) for o in outcomes) == 1, outcomes
    assert sum(isinstance(o, ChangeClaimConflict) for o in outcomes) == 1, outcomes
    assert uses_taken(store_settings, g1) == 1
    stored_g1 = repo.get(g1.grant_id)
    assert stored_g1 is not None and stored_g1.uses_remaining == 0


def test_consume_and_claim_change_with_valid_approval_and_bad_grant_raises_plain_conflict_and_retries(
    store_settings: Any,
) -> None:
    """Valid unclaimed approval + spent/revoked grant raises plain AccessStoreConflict and leaves both intact."""

    ua_agent = worker(store_settings)
    g_fresh = give_one_use(store_settings, ua_agent, "apply_change")
    g_spent = give_one_use(store_settings, ua_agent, "set_up_tools")
    g_revoked = give_one_use(store_settings, ua_agent, "list_execution_profiles")
    repo = AccessRepository(store_settings)
    req = _granted_change_request("access_req_bad_grant_1")
    repo.create_request(req)

    repo.consume_all((g_spent.grant_id,), at=NOW)
    repo.revoke(g_revoked.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)
    version_before = repo.version(TEAM)

    for bad_id in (g_spent.grant_id, g_revoked.grant_id):
        for order in ((g_fresh.grant_id, bad_id), (bad_id, g_fresh.grant_id)):
            with pytest.raises(AccessStoreConflict) as exc_info:
                repo.consume_and_claim_change(order, req.request_id, at=NOW)
            assert type(exc_info.value) is AccessStoreConflict
            assert not isinstance(exc_info.value, ChangeClaimConflict)
            stored_fresh = repo.get(g_fresh.grant_id)
            assert stored_fresh is not None and stored_fresh.uses_remaining == 1
            assert uses_taken(store_settings, g_fresh) == 0
            assert repo.version(TEAM) == version_before
            stored_req = repo.get_request(req.request_id)
            assert stored_req is not None and stored_req.applied_at_utc is None

    claimed = repo.consume_and_claim_change((g_fresh.grant_id,), req.request_id, at=NOW)
    assert claimed.applied_at_utc == NOW
    stored_fresh = repo.get(g_fresh.grant_id)
    assert stored_fresh is not None and stored_fresh.uses_remaining == 0
    assert uses_taken(store_settings, g_fresh) == 1
    assert repo.version(TEAM) == version_before + 1


def test_cross_side_one_time_consumption_race_is_all_or_nothing_on_both_backends(
    store_settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C11 / A3: service-level cross-side one-time race rolls back atomically on SQLite and PostgreSQL."""

    member = PersonPrincipal("member-race-1", TEAM, ("member",))
    worker_principal = AgentPrincipal(WORKER_ID, WORKER_TYPE, "worker", TEAM)
    worker_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}")
    member_subject = SubjectRefV1(kind=SubjectKind.USER, id=member.person_id)
    target = TargetRefV1(kind=TargetKind.TOOL, id="fn:team_skills")
    task_id = "req-cross-side-race"

    repo = AccessRepository(store_settings)
    cedar = CedarAccessClient(binary=str(BINARY))
    try:
        service = AccessService(store=repo, catalog=load_catalog(), cedar=cedar, team_id=TEAM)
        g_agent = service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=worker_subject,
                target=target,
                level=AccessLevel.WRITE,
                for_person_id=member.person_id,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=task_id,
                uses_remaining=1,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
            ),
        )
        g_person = service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=member_subject,
                target=target,
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=task_id,
                uses_remaining=1,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
            ),
        )
        skill_op = OperationResolutionV1(
            tool_id="fn:team_skills",
            operation="change.team_skill_install",
            level=AccessLevel.WRITE,
            source=ClassificationSource.TRUSTED,
        )
        real_consume_all = repo.consume_all

        def spend_person_before_consume(grant_ids: Any, *, at: datetime) -> tuple[str, ...]:
            ids = tuple(grant_ids)
            assert set(ids) == {g_agent.grant_id, g_person.grant_id}
            real_consume_all((g_person.grant_id,), at=at)
            return real_consume_all(ids, at=at)

        monkeypatch.setattr(repo, "consume_all", spend_person_before_consume)
        denied = service.decide(agent=worker_principal, person=member, resolution=skill_op, task_id=task_id)
        assert not denied.allowed
        assert denied.consumed_grant_ids == ()
        stored_agent = repo.get(g_agent.grant_id)
        assert stored_agent is not None and stored_agent.uses_remaining == 1
        assert uses_taken(store_settings, g_agent) == 0
    finally:
        cedar.close()
