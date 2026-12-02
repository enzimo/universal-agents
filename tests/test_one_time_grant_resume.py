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
from access_control.requests import AccessRequests, AccessReviewChoice
from custom_agents import access_runtime, change_approvals
from custom_agents.access_runtime import AccessDecisionHook
from custom_agents.default_tools import builtin_tool_catalog
from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor, DurableWaitStopHook
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_tools.providers.changes import apply_change as real_apply_change
from custom_tools.runtime_context import (
    TOOL_SETUP_RUN_KIND,
    pending_durable_wait,
    request_durable_wait,
    set_agent_ref,
    task_work,
)
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import context_signer, context_verify_keys

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-1"
OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
NOW = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
WORKER_TYPE = "WebResearchAgent"
WORKER_ID = f"agent-{WORKER_TYPE}"
TOOL_IDS = {"set_up_tools": "fn:tool_setup", "apply_change": "fn:changes"}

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
        tools=tools if tools is not None else [set_up_tools, real_apply_change],
        callback_handler=None,
        hooks=[AccessDecisionHook(ua_agent), DurableWaitStopHook()],
        tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_turn_of=catalog.pauses_turn),
    )


def give_one_use(storage: Any, ua_agent: SimpleNamespace, function: str) -> GrantV1:
    """The person gives the worker's task one use of the tool behind ``function``."""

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
                target=TargetRefV1(kind=TargetKind.TOOL, id=TOOL_IDS[function]),
                level=AccessLevel.WRITE,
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
    """Minimal ChangeAdapter recording apply calls for C07 tests."""

    def __init__(self, change_id: str, *, plan_digest: str = "sha256:plan-v1") -> None:
        self.change_id = change_id
        self.plan_digest = plan_digest
        self.applied: list[ChangeApproval] = []

    def describe(self, _agent: Any, change_id: str) -> ChangeProposalV1:
        assert change_id == self.change_id
        return ChangeProposalV1(
            kind="runtime_settings",
            change_id=self.change_id,
            plan_digest=self.plan_digest,
            title="Update runtime settings",
            summary="Apply staged runtime settings plan.",
            effect=("Update runtime settings",),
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


def test_sibling_calls_in_same_step_cannot_share_one_time_grant(storage) -> None:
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
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "apply_change")
    adapter = _RecordingChangeAdapter("chg-held-1")
    monkeypatch.setattr(change_approvals, "change_adapter", lambda cid: adapter)
    monkeypatch.setattr(
        AccessRequests,
        "submit_change",
        lambda self, **_kwargs: SimpleNamespace(already_held=True, request=None),
    )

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
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 0
    assert uses_taken(storage, grant) == 1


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
        read_grant = repo.get
        consume = repo.consume

        def read_then_revoke(grant_id: str):
            snapshot = read_grant(grant_id)
            assert snapshot is not None and snapshot.status.value == "active"
            if revocation == "revoke":
                other_writer.revoke(
                    grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW
                )
            else:
                assert grant_id in other_writer.end_task_grants(TEAM, [ua_agent.work_id], at=NOW)
            assert other_writer.get(grant_id).status.value == "revoked"
            return snapshot

        def consume_after_revocation(grant_id: str, *, at: datetime):
            with monkeypatch.context() as patch:
                patch.setattr(repo, "get", read_then_revoke)
                return consume(grant_id, at=at)

        monkeypatch.setattr(repo, "consume", consume_after_revocation)
        result = decide_once(service, ua_agent.work_id, consume=True)

        assert not result.allowed
        assert not result.consumed_grant_ids
        assert uses_taken(store_settings, grant) == 0
    finally:
        cedar.close()
