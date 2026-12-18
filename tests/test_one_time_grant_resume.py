"""A one-time grant serves the one tool call that used it, also when that call pauses and resumes.

A tool that waits for a person inside itself (``apply_change``,
``set_up_tools``, the access workflow and proposal tools) pauses with a
Strands interrupt, and Strands runs the call again from its start when it
resumes, its before-call hooks included. The access hook
(``custom_agents.access_runtime``) therefore decides the same call twice.
These tests check that the resumed call keeps the use it took, and that no
other call passes on that use: not a sibling call in the same model step, not
a later call, and not the fresh call a task makes after a restart (a paused
call lives only in its process, so a restart never resumes it).

Real pieces: Cedar, the access store (SQLite; PostgreSQL with
``LIVE_TEST_POSTGRES_DSN``), the access service, the access hook, and Strands
agents on the locked SDK version with the runtime's tool executor and
Strands' own interrupt and resume. Only the model is scripted; no provider is
called.
"""

from __future__ import annotations

import asyncio
import json
import logging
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
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from tests.task_work_support import bind_task
from custom_agents import access_runtime
from custom_agents.access_runtime import AccessDecisionHook
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from access_catalog.default_tools import builtin_tool_catalog
from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from storage.access_repository import AccessRepository, AccessStoreConflict
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-1"
OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
MEMBER = PersonPrincipal("user-2", TEAM, ("member",))
RESTRICTED_PERSON = PersonPrincipal("user-3", TEAM, ())
NOW = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
WORKER_TYPE = "WebResearchAgent"
WORKER_ID = f"agent-{WORKER_TYPE}"
TOOL_IDS = {
    "set_up_tools": "fn:tool_setup",
    "apply_change": "fn:changes",
    "open_execution_ssh_session": "fn:execution_control",
}

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

# What each scripted tool did, in order: "<function>:<toolUseId>:<step>".
RAN: list[str] = []


def _wait_for_a_person(function: str, tool_context: ToolContext) -> str:
    call = tool_context.tool_use["toolUseId"]
    RAN.append(f"{function}:{call}:start")
    answer = tool_context.interrupt(f"wait-{function}", reason={"why": "a person decides"})
    RAN.append(f"{function}:{call}:{answer}")
    return f"{function} finished"


# Named like the catalog functions, so the access hook decides them as those
# tools; each pauses inside itself the way the real ones wait for a person.
@tool(context=True)
def set_up_tools(tool_context: ToolContext) -> str:
    """Wait until the tools a request needs are set up."""
    return _wait_for_a_person("set_up_tools", tool_context)


@tool(context=True)
def apply_change(tool_context: ToolContext) -> str:
    """Apply a staged change once a person approves it."""
    return _wait_for_a_person("apply_change", tool_context)


@tool(context=True)
def open_execution_ssh_session(tool_context: ToolContext) -> str:
    """Open an SSH session (pauses inside itself for hook/resume testing)."""
    return _wait_for_a_person("open_execution_ssh_session", tool_context)


class ScriptedModel(Model):
    """Asks for the given calls, one list per model step; then answers in text."""

    def __init__(self, steps: list[list[tuple[str, str]]]) -> None:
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
            for function, call in self.steps[self.step - 1]:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": call, "name": function}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}}
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.fixture
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    forget_task_context_keys()


def worker(storage: Any, *, person: PersonPrincipal = OWNER, task_id: str = "task-1") -> SimpleNamespace:
    """A worker running one task for ``person``, with the task's signed context (as in production)."""

    signed = signed_task_token(person.person_id, team_id=TEAM, roles=person.roles, root_task_id=task_id)
    meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed), conversation_id="conv-1")
    task_manager = SimpleNamespace(
        storage_settings=storage,
        current_task_id=task_id,
        get_task_info=lambda _task_id: SimpleNamespace(meta=meta),
        add_task_terminal_callback=lambda _callback: None,
        add_task_release_callback=lambda _callback: None,
    )
    # The turn's calls work for this task; asyncio.run copies the binding (tests.task_work_support).
    bind_task(task_id)
    return SimpleNamespace(
        id=WORKER_ID,
        named_agent_type=WORKER_TYPE,
        team_id=TEAM,
        is_team_lead=False,
        access_role="worker",
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=task_manager,
        instance_root=None,
        work_id=signed.bound_to.request_id,
        logger=logging.getLogger(f"test.{WORKER_TYPE}"),
        stores=AgentStoreRegistry(),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )


def strands_agent(ua_agent: SimpleNamespace, steps: list[list[tuple[str, str]]]) -> Agent:
    return Agent(
        model=ScriptedModel(steps),
        tools=[set_up_tools, apply_change, open_execution_ssh_session],
        callback_handler=None,
        hooks=[AccessDecisionHook(ua_agent)],
        tool_executor=ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
    )


def give_grant(
    storage: Any,
    *,
    subject: SubjectRefV1,
    tool_id: str,
    level: AccessLevel = AccessLevel.WRITE,
    lifetime: GrantLifetime = GrantLifetime.ONE_TIME,
    task_id: str | None = None,
    uses: int | None = 1,
    for_person_id: str | None = None,
) -> GrantV1:
    """Create a grant on ``tool_id`` as OWNER through AccessService."""

    service = AccessService(
        store=AccessRepository(storage), catalog=load_catalog(None), cedar=CedarAccessClient(binary=str(BINARY)), team_id=TEAM
    )
    try:
        return service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=subject,
                target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
                level=level,
                lifetime=lifetime,
                task_id=task_id if lifetime in {GrantLifetime.ONE_TIME, GrantLifetime.TASK} else None,
                uses_remaining=uses if lifetime is GrantLifetime.ONE_TIME else None,
                for_person_id=for_person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=datetime.now(timezone.utc),
            ),
        )
    finally:
        service.cedar.close()


def give_one_use_tool(
    storage: Any, ua_agent: SimpleNamespace, tool_id: str, *, level: AccessLevel = AccessLevel.WRITE
) -> GrantV1:
    """The person gives the worker's task one use of ``tool_id``."""

    return give_grant(
        storage,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
        tool_id=tool_id,
        level=level,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
        for_person_id=OWNER.person_id,
    )


def give_one_use(storage: Any, ua_agent: SimpleNamespace, function: str) -> GrantV1:
    """The person gives the worker's task one use of the tool behind ``function``."""

    return give_one_use_tool(storage, ua_agent, TOOL_IDS[function])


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


def resume(agent: Agent, paused: Any, answer: str = "approved") -> Any:
    [interrupt] = paused.interrupts
    return asyncio.run(agent.invoke_async([{"interruptResponse": {"interruptId": interrupt.id, "response": answer}}]))


@pytest.mark.parametrize(
    ("function", "later_call"),
    [
        ("set_up_tools", "call-2"),
        ("open_execution_ssh_session", "call-2"),
        # Some model servers repeat their tool use ids in later steps.
        ("set_up_tools", "call-1"),
    ],
)
def test_a_paused_call_resumes_under_its_one_time_grant_and_a_later_call_is_refused(
    storage, function: str, later_call: str
) -> None:
    RAN.clear()
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, function)
    agent = strands_agent(ua_agent, [[(function, "call-1")], [(function, later_call)]])

    paused = asyncio.run(agent.invoke_async("go"))

    assert paused.stop_reason == "interrupt"
    assert RAN == [f"{function}:call-1:start"]
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 0

    resume(agent, paused)

    # Strands runs the paused call again from its start, and it finishes under the use it took.
    assert RAN == [f"{function}:call-1:start", f"{function}:call-1:start", f"{function}:call-1:approved"]
    first_step, later_step = step_results(agent)
    assert first_step["call-1"]["status"] == "success", first_step["call-1"]
    # The model's next step calls the tool again: a different call, so the used grant does not cover it.
    assert refused(later_step[later_call]), later_step[later_call]
    assert uses_taken(storage, grant) == 1


def test_a_sibling_call_in_the_same_step_cannot_pass_on_the_use(storage) -> None:
    RAN.clear()
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "set_up_tools")
    # set_up_tools changes no record, so Strands decides and runs both calls side by side.
    agent = strands_agent(
        ua_agent, [[("set_up_tools", "call-a"), ("set_up_tools", "call-b")], [("set_up_tools", "call-c")]]
    )

    paused = asyncio.run(agent.invoke_async("go"))

    assert paused.stop_reason == "interrupt"
    [started] = [entry.split(":")[1] for entry in RAN]
    sibling = ({"call-a", "call-b"} - {started}).pop()

    resume(agent, paused)

    assert RAN == [f"set_up_tools:{started}:start", f"set_up_tools:{started}:start", f"set_up_tools:{started}:approved"]
    first_step, later_step = step_results(agent)
    assert first_step[started]["status"] == "success", first_step[started]
    assert refused(first_step[sibling]), first_step[sibling]
    assert refused(later_step["call-c"]), later_step["call-c"]
    assert uses_taken(storage, grant) == 1


def test_after_a_restart_the_tasks_fresh_call_cannot_use_what_the_paused_call_took(storage) -> None:
    """A paused call lives only in its process (no Strands session is stored), so a restart never resumes it.

    The task then continues with a fresh model turn (``custom_agents.task_steering_runtime``), whose call
    is another call, even when the model server repeats the tool use id.
    """

    RAN.clear()
    ua_agent = worker(storage)
    grant = give_one_use(storage, ua_agent, "set_up_tools")
    paused = asyncio.run(strands_agent(ua_agent, [[("set_up_tools", "call-1")]]).invoke_async("go"))
    assert paused.stop_reason == "interrupt"

    # The process stops: its paused Strands agent and its access service are gone.
    access_runtime._runtime_access.cache_clear()
    fresh = strands_agent(ua_agent, [[("set_up_tools", "call-1")]])
    asyncio.run(fresh.invoke_async("Continue the task."))

    [[result]] = [list(step.values()) for step in step_results(fresh)]
    assert refused(result), result
    assert RAN == ["set_up_tools:call-1:start"]
    assert uses_taken(storage, grant) == 1


@pytest.mark.parametrize(
    ("function", "person"),
    [
        pytest.param("open_execution_ssh_session", MEMBER, id="member-execution-control"),
        pytest.param("set_up_tools", RESTRICTED_PERSON, id="tool-setup-person-one-time"),
    ],
)
def test_person_one_time_grant_through_hook_spends_once_resumes_and_refuses_second(
    storage, function: str, person: PersonPrincipal
) -> None:
    """A1/A2: Through the real hook and executor, a person one-time grant is spent once, kept on resume, and refused next."""

    RAN.clear()
    ua_agent = worker(storage, person=person)
    tool_id = TOOL_IDS[function]
    give_grant(
        storage,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
        tool_id=tool_id,
        lifetime=GrantLifetime.TASK,
        task_id=ua_agent.work_id,
        uses=None,
        for_person_id=person.person_id,
    )
    person_grant = give_grant(
        storage,
        subject=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
        tool_id=tool_id,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
    )
    agent = strands_agent(ua_agent, [[(function, "call-1")], [(function, "call-2")]])

    paused = asyncio.run(agent.invoke_async("go"))

    assert paused.stop_reason == "interrupt"
    assert RAN == [f"{function}:call-1:start"]
    assert AccessRepository(storage).get(person_grant.grant_id).uses_remaining == 0

    resume(agent, paused)

    assert RAN == [f"{function}:call-1:start", f"{function}:call-1:start", f"{function}:call-1:approved"]
    first_step, later_step = step_results(agent)
    assert first_step["call-1"]["status"] == "success", first_step["call-1"]
    assert refused(later_step["call-2"]), later_step["call-2"]
    assert uses_taken(storage, person_grant) == 1


def test_person_one_time_grant_through_hook_refused_spends_nothing_and_lasting_dominates(storage) -> None:
    """A1: Through the real hook and executor, refusal on either side spends nothing and a lasting person grant dominates."""

    RAN.clear()
    ua_agent = worker(storage, person=MEMBER)
    tool_id = TOOL_IDS["open_execution_ssh_session"]
    worker_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}")
    member_subject = SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id)

    # 1. Agent lacks access, person holds one-time -> refused, person one-time stays unspent.
    person_once = give_grant(
        storage,
        subject=member_subject,
        tool_id=tool_id,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
    )
    agent_denied = strands_agent(ua_agent, [[("open_execution_ssh_session", "call-agent-denied")]])
    asyncio.run(agent_denied.invoke_async("go"))
    assert refused(step_results(agent_denied)[0]["call-agent-denied"])
    assert AccessRepository(storage).get(person_once.grant_id).uses_remaining == 1
    assert uses_taken(storage, person_once) == 0

    # 2. Person lacks access, agent holds one-time -> refused, agent one-time stays unspent.
    AccessRepository(storage).revoke(
        person_once.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW
    )
    agent_once = give_grant(
        storage,
        subject=worker_subject,
        tool_id=tool_id,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
        for_person_id=MEMBER.person_id,
    )
    person_denied = strands_agent(ua_agent, [[("open_execution_ssh_session", "call-person-denied")]])
    asyncio.run(person_denied.invoke_async("go"))
    assert refused(step_results(person_denied)[0]["call-person-denied"])
    assert AccessRepository(storage).get(agent_once.grant_id).uses_remaining == 1
    assert uses_taken(storage, agent_once) == 0

    # 3. Lasting person-side (TEAM) grant dominates: person one-time grant stays unspent while call succeeds.
    person_once_2 = give_grant(
        storage,
        subject=member_subject,
        tool_id=tool_id,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
    )
    give_grant(
        storage,
        subject=SubjectRefV1(kind=SubjectKind.TEAM, id=TEAM),
        tool_id=tool_id,
        lifetime=GrantLifetime.UNTIL_REVOKED,
        uses=None,
    )
    give_grant(
        storage,
        subject=worker_subject,
        tool_id=tool_id,
        lifetime=GrantLifetime.TASK,
        task_id=ua_agent.work_id,
        uses=None,
        for_person_id=MEMBER.person_id,
    )
    allowed_agent = strands_agent(ua_agent, [[("open_execution_ssh_session", "call-lasting")]])
    paused = asyncio.run(allowed_agent.invoke_async("go"))
    assert paused.stop_reason == "interrupt"
    resume(allowed_agent, paused)
    assert step_results(allowed_agent)[0]["call-lasting"]["status"] == "success"
    assert AccessRepository(storage).get(person_once_2.grant_id).uses_remaining == 1
    assert uses_taken(storage, person_once_2) == 0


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


def decide_with(service: AccessService, operation_id: str | None, work_id: str):
    from access_control.entities import AgentPrincipal

    return service.decide(
        agent=AgentPrincipal(WORKER_ID, WORKER_TYPE, "worker", TEAM, work_id=work_id),
        person=OWNER,
        resolution=service.catalog.resolve_function("apply_change", {}),
        task_id=work_id,
        operation_id=operation_id,
    )


def test_a_use_belongs_to_the_call_that_took_it_also_after_the_store_is_opened_again(store_settings) -> None:
    ua_agent = worker(store_settings)
    grant = give_one_use(store_settings, ua_agent, "apply_change")
    cedar = CedarAccessClient(binary=str(BINARY))
    try:
        service = AccessService(store=AccessRepository(store_settings), catalog=load_catalog(None), cedar=cedar, team_id=TEAM)

        first = decide_with(service, "tool_call:one", ua_agent.work_id)
        again = decide_with(service, "tool_call:one", ua_agent.work_id)

        assert first.allowed and first.consumed_grant_ids == (grant.grant_id,)
        assert again.allowed and again.consumed_grant_ids == (grant.grant_id,)
        assert not decide_with(service, "tool_call:two", ua_agent.work_id).allowed
        assert not decide_with(service, None, ua_agent.work_id).allowed
        # The record is in the store, not in the process that took the use.
        reopened = AccessService(store=AccessRepository(store_settings), catalog=load_catalog(None), cedar=cedar, team_id=TEAM)
        assert decide_with(reopened, "tool_call:one", ua_agent.work_id).allowed
        assert not decide_with(reopened, "tool_call:three", ua_agent.work_id).allowed
        # Only one use was ever taken, and the log names the call that took it.
        consumed = [e for e in reopened.store.events(TEAM, grant_id=grant.grant_id) if e.kind == "grant_consumed"]
        assert [event.detail for event in consumed] == [{"operation_id": "tool_call:one"}]
        assert reopened.store.get(grant.grant_id).uses_remaining == 0
        # Revoking the grant while the call waits stops it when it resumes.
        reopened.store.revoke(grant.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)
        assert not decide_with(reopened, "tool_call:one", ua_agent.work_id).allowed
    finally:
        cedar.close()


def test_consume_all_atomicity_held_uses_and_concurrent_race(store_settings) -> None:
    """consume_all is all-or-nothing across grants, keeps held uses, and serializes concurrent races."""

    import threading

    ua_agent = worker(store_settings)
    repo = AccessRepository(store_settings)

    # 1. Deterministic atomicity: second grant already spent -> first grant untouched, conflict names second.
    g1 = give_one_use_tool(store_settings, ua_agent, "code:shell", level=AccessLevel.FULL)
    g2 = give_one_use_tool(store_settings, ua_agent, "code:unconfined", level=AccessLevel.FULL)
    assert repo.consume(g2.grant_id, at=NOW, operation_id="tool_call:other") is True
    version_before = repo.version(TEAM)
    with pytest.raises(AccessStoreConflict) as exc_info:
        repo.consume_all((g1.grant_id, g2.grant_id), at=NOW, operation_id="tool_call:atomic")
    assert exc_info.value.grant_id == g2.grant_id
    assert repo.get(g1.grant_id).uses_remaining == 1
    assert repo.held_grant_ids("tool_call:atomic") == frozenset()
    assert repo.version(TEAM) == version_before
    assert uses_taken(store_settings, g1) == 0

    # 2. Mixed held + unspent in one consume_all, then idempotent replay, then revoked held grant aborts batch.
    g3 = give_one_use_tool(store_settings, ua_agent, "fn:knowledge", level=AccessLevel.WRITE)
    assert repo.consume_all((g1.grant_id,), at=NOW, operation_id="tool_call:mix") == ((g1.grant_id,), ())
    assert repo.consume_all((g1.grant_id, g3.grant_id), at=NOW, operation_id="tool_call:mix") == (
        (g3.grant_id,),
        (g1.grant_id,),
    )
    assert repo.consume_all((g1.grant_id, g3.grant_id), at=NOW, operation_id="tool_call:mix") == (
        (),
        (g1.grant_id, g3.grant_id),
    )
    assert repo.held_grant_ids("tool_call:mix") == frozenset({g1.grant_id, g3.grant_id})
    assert uses_taken(store_settings, g1) == 1
    assert uses_taken(store_settings, g3) == 1

    g4 = give_one_use_tool(store_settings, ua_agent, "fn:files", level=AccessLevel.WRITE)
    repo.revoke(g1.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)
    with pytest.raises(AccessStoreConflict) as revoked_exc:
        repo.consume_all((g1.grant_id, g4.grant_id), at=NOW, operation_id="tool_call:mix")
    assert revoked_exc.value.grant_id == g1.grant_id
    assert repo.get(g4.grant_id).uses_remaining == 1
    assert uses_taken(store_settings, g4) == 0

    # 3. Concurrent race: op_a wants (g_a, g_shared) while op_b wants (g_shared,).
    g_a = give_one_use_tool(store_settings, ua_agent, "code:python", level=AccessLevel.FULL)
    g_shared = give_one_use_tool(store_settings, ua_agent, "fn:schedules", level=AccessLevel.WRITE)
    barrier = threading.Barrier(2)
    outcomes: dict[str, Any] = {}

    def run(name: str, ids: tuple[str, ...]) -> None:
        writer = AccessRepository(store_settings)
        barrier.wait(10)
        try:
            outcomes[name] = writer.consume_all(ids, at=NOW, operation_id=f"tool_call:{name}")
        except AccessStoreConflict as exc:
            outcomes[name] = exc

    threads = [
        threading.Thread(target=run, args=("a", (g_a.grant_id, g_shared.grant_id))),
        threading.Thread(target=run, args=("b", (g_shared.grant_id,))),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    if isinstance(outcomes["b"], AccessStoreConflict):
        # Thread A won both g_a and g_shared; Thread B lost on g_shared.
        assert outcomes["a"] == ((g_a.grant_id, g_shared.grant_id), ())
        assert outcomes["b"].grant_id == g_shared.grant_id
        assert repo.get(g_a.grant_id).uses_remaining == 0
        assert repo.get(g_shared.grant_id).uses_remaining == 0
        assert repo.held_grant_ids("tool_call:a") == frozenset({g_a.grant_id, g_shared.grant_id})
        assert repo.held_grant_ids("tool_call:b") == frozenset()
    else:
        # Thread B won g_shared; Thread A lost on g_shared and left g_a untouched.
        assert outcomes["b"] == ((g_shared.grant_id,), ())
        assert isinstance(outcomes["a"], AccessStoreConflict)
        assert outcomes["a"].grant_id == g_shared.grant_id
        assert repo.get(g_a.grant_id).uses_remaining == 1
        assert repo.get(g_shared.grant_id).uses_remaining == 0
        assert repo.held_grant_ids("tool_call:a") == frozenset()
        assert repo.held_grant_ids("tool_call:b") == frozenset({g_shared.grant_id})


def test_person_and_agent_one_time_grants_consume_atomically_across_stores(store_settings) -> None:
    """A1/A2: Both SQLite and PostgreSQL atomically consume agent + person one-time grants and keep them on operation_id."""

    from access_control.entities import AgentPrincipal

    ua_agent = worker(store_settings, person=MEMBER)
    tool_id = "fn:execution_control"
    agent_grant = give_grant(
        store_settings,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
        tool_id=tool_id,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
        for_person_id=MEMBER.person_id,
    )
    person_grant = give_grant(
        store_settings,
        subject=SubjectRefV1(kind=SubjectKind.USER, id=MEMBER.person_id),
        tool_id=tool_id,
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
    )
    cedar = CedarAccessClient(binary=str(BINARY))
    try:
        service = AccessService(
            store=AccessRepository(store_settings), catalog=load_catalog(None), cedar=cedar, team_id=TEAM
        )
        principal = AgentPrincipal(WORKER_ID, WORKER_TYPE, "worker", TEAM, work_id=ua_agent.work_id)
        resolution = service.catalog.resolve_function("open_execution_ssh_session", {})

        first = service.decide(
            agent=principal, person=MEMBER, resolution=resolution, task_id=ua_agent.work_id, operation_id="tool_call:both-1"
        )
        replay = service.decide(
            agent=principal, person=MEMBER, resolution=resolution, task_id=ua_agent.work_id, operation_id="tool_call:both-1"
        )
        second = service.decide(
            agent=principal, person=MEMBER, resolution=resolution, task_id=ua_agent.work_id, operation_id="tool_call:both-2"
        )

        assert first.allowed and set(first.consumed_grant_ids) == {agent_grant.grant_id, person_grant.grant_id}
        assert replay.allowed and set(replay.consumed_grant_ids) == {agent_grant.grant_id, person_grant.grant_id}
        assert not second.allowed and not second.consumed_grant_ids
        assert uses_taken(store_settings, agent_grant) == 1
        assert uses_taken(store_settings, person_grant) == 1
        assert AccessRepository(store_settings).get(agent_grant.grant_id).uses_remaining == 0
        assert AccessRepository(store_settings).get(person_grant.grant_id).uses_remaining == 0
    finally:
        cedar.close()


def test_apply_change_defers_one_time_grant_across_wait_restart_and_stale_plan(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #257 / C08a: apply_change defers fn:changes consumption in the hook, survives Inbox wait/restart,
    keeps fn:changes unspent on stale-plan mismatch (_consume_stale_approval), and spends atomically on apply."""

    from access_control.changes import ChangeApproval
    from custom_messages.contracts.access_v2 import (
        AccessReviewChoice,
        ChangeProposalV1,
    )
    from custom_tools.providers import changes as changes_provider
    from custom_tools.runtime_context import set_agent_ref

    ua_agent = worker(storage, person=RESTRICTED_PERSON)
    agent_grant = give_grant(
        storage,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
        tool_id="fn:changes",
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
        for_person_id=RESTRICTED_PERSON.person_id,
    )
    person_grant = give_grant(
        storage,
        subject=SubjectRefV1(kind=SubjectKind.USER, id=RESTRICTED_PERSON.person_id),
        tool_id="fn:changes",
        lifetime=GrantLifetime.ONE_TIME,
        task_id=ua_agent.work_id,
        uses=1,
    )

    # 1. Pre-tool hook checks apply_change with consume=False (DEFERRED_CONSUME_FUNCTIONS).
    assert "apply_change" in access_runtime.DEFERRED_CONSUME_FUNCTIONS
    RAN.clear()
    hook_agent = strands_agent(ua_agent, [[("apply_change", "call-defer-1")]])
    paused = asyncio.run(hook_agent.invoke_async("go"))
    assert paused.stop_reason == "interrupt"
    assert AccessRepository(storage).get(agent_grant.grant_id).uses_remaining == 1
    assert AccessRepository(storage).get(person_grant.grant_id).uses_remaining == 1

    # Even after a simulated restart clearing caches, both grants remain unspent.
    access_runtime._runtime_access.cache_clear()
    assert AccessRepository(storage).get(agent_grant.grant_id).uses_remaining == 1
    assert AccessRepository(storage).get(person_grant.grant_id).uses_remaining == 1

    # 2. Wire a fake ChangeAdapter to test real changes._decide_and_apply.
    applied_calls: list[tuple[str, ChangeApproval]] = []
    plan_state = {"digest": "digest-v1"}

    class _FakeAdapter:
        def describe(self, _agent: Any, change_id: str) -> ChangeProposalV1:
            return ChangeProposalV1(
                change_id=change_id,
                kind="runtime_settings",
                title="Update setting",
                summary="Update setting from a to b.",
                plan_digest=plan_state["digest"],
                effect=("setting: a -> b",),
                owner_person_id=RESTRICTED_PERSON.person_id,
            )

        def apply(self, _agent: Any, change_id: str, approval: ChangeApproval) -> dict[str, Any]:
            applied_calls.append((change_id, approval))
            return {"ok": True, "change_id": change_id}

    monkeypatch.setattr("custom_agents.change_approvals.change_adapter", lambda _cid: _FakeAdapter())

    class _InterruptStop(BaseException):
        def __init__(self, reason: dict[str, Any]) -> None:
            self.reason = reason

    class _FakeContext:
        def __init__(self, tool_use_id: str, change_id: str, *, resume: bool = False) -> None:
            self.tool_use = {"toolUseId": tool_use_id, "input": {"change_id": change_id, "reason": "go"}}
            self._resume = resume

        def interrupt(self, _name: str, reason: dict[str, Any]) -> Any:
            if self._resume:
                return {"status": "granted"}
            raise _InterruptStop(reason)

    set_agent_ref(ua_agent)
    try:
        # 2a. Stale-plan mismatch after approval uses plain claim_change and leaves BOTH fn:changes grants unspent (C08a).
        with pytest.raises(_InterruptStop) as exc_stale:
            changes_provider._decide_and_apply("chg-stale", "go", _FakeContext("tu-stale", "chg-stale"), False)
        stale_req_id = exc_stale.value.reason["access_request_id"]
        access_runtime.runtime_requests(ua_agent).decide(stale_req_id, OWNER, AccessReviewChoice.APPROVE)
        plan_state["digest"] = "digest-changed"
        stale_res = changes_provider._decide_and_apply(
            "chg-stale", "go", _FakeContext("tu-stale", "chg-stale", resume=True), False
        )
        assert isinstance(stale_res, dict) and stale_res["status"] == "refused"
        assert AccessRepository(storage).get_request(stale_req_id).applied_at_utc is not None
        assert AccessRepository(storage).get(agent_grant.grant_id).uses_remaining == 1
        assert AccessRepository(storage).get(person_grant.grant_id).uses_remaining == 1

        # 2b. Fresh Inbox approval + matching digest consumes BOTH one-time fn:changes grants and claims atomically.
        plan_state["digest"] = "digest-v2"
        with pytest.raises(_InterruptStop) as exc_ok:
            changes_provider._decide_and_apply("chg-ok", "go", _FakeContext("tu-ok", "chg-ok"), False)
        ok_req_id = exc_ok.value.reason["access_request_id"]
        assert AccessRepository(storage).get(agent_grant.grant_id).uses_remaining == 1
        assert AccessRepository(storage).get(person_grant.grant_id).uses_remaining == 1
        access_runtime.runtime_requests(ua_agent).decide(ok_req_id, OWNER, AccessReviewChoice.APPROVE)

        # Simulate restart before applying: fresh call after restart spends both grants and claims once.
        access_runtime._runtime_access.cache_clear()
        ok_res = changes_provider._decide_and_apply(
            "chg-ok", "go", _FakeContext("tu-ok", "chg-ok", resume=True), False
        )
        assert isinstance(ok_res, changes_provider._Applied)
        assert len(applied_calls) == 1 and applied_calls[0][0] == "chg-ok"
        assert AccessRepository(storage).get_request(ok_req_id).applied_at_utc is not None
        assert AccessRepository(storage).get(agent_grant.grant_id).uses_remaining == 0
        assert AccessRepository(storage).get(person_grant.grant_id).uses_remaining == 0
    finally:
        set_agent_ref(None)


def test_apply_change_held_path_block_race_fallback_and_c02_action_digest(
    storage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C12: held-path immediate consume, mid-flight block refusal (no Inbox fallback), concurrent target
    grant exhaustion falling back to Inbox, and C02 action_digest enforcement inside apply_change."""

    from access_control.action_binding import compute_action_digest
    from access_control.changes import ChangeApproval
    from custom_messages.contracts.access_v2 import (
        AccessReviewChoice,
        ChangeProposalV1,
    )
    from custom_tools.providers import changes as changes_provider
    from custom_tools.runtime_context import set_agent_ref

    ua_agent = worker(storage, person=OWNER)
    applied_calls: list[tuple[str, ChangeApproval]] = []

    class _ModelChoiceAdapter:
        def describe(self, _agent: Any, change_id: str) -> ChangeProposalV1:
            return ChangeProposalV1(
                change_id=change_id,
                kind="model_choice",
                title="Switch model",
                summary="Switch model to fast.",
                plan_digest=f"digest-{change_id}",
                effect=("model: old -> fast",),
                owner_person_id=OWNER.person_id,
            )

        def apply(self, _agent: Any, change_id: str, approval: ChangeApproval) -> dict[str, Any]:
            applied_calls.append((change_id, approval))
            return {"ok": True, "change_id": change_id}

    monkeypatch.setattr("custom_agents.change_approvals.change_adapter", lambda _cid: _ModelChoiceAdapter())

    class _InterruptStop(BaseException):
        def __init__(self, reason: dict[str, Any]) -> None:
            self.reason = reason

    class _FakeContext:
        def __init__(self, tool_use_id: str, change_id: str, *, resume: bool = False) -> None:
            self.tool_use = {"toolUseId": tool_use_id, "input": {"change_id": change_id, "reason": "go"}}
            self._resume = resume

        def interrupt(self, _name: str, reason: dict[str, Any]) -> Any:
            if self._resume:
                return {"status": "granted"}
            raise _InterruptStop(reason)

    set_agent_ref(ua_agent)
    try:
        # 1. Immediate held_access consumes BOTH one-time fn:changes and one-time fn:model_choice together once.
        g_changes_1 = give_one_use_tool(storage, ua_agent, "fn:changes")
        g_target_1 = give_one_use_tool(storage, ua_agent, "fn:model_choice")
        res1 = changes_provider._decide_and_apply("chg-held-1", "go", _FakeContext("tu-h1", "chg-held-1"), False)
        assert isinstance(res1, changes_provider._Applied)
        assert res1.approval.mode.value == "held_access"
        assert AccessRepository(storage).get(g_changes_1.grant_id).uses_remaining == 0
        assert AccessRepository(storage).get(g_target_1.grant_id).uses_remaining == 0

        # 2. Target blocked between submit_change's holds() and decide_held_change: refuses with access_denied,
        # opens NO Inbox request, and leaves fn:changes one-time grant unspent.
        g_changes_2 = give_one_use_tool(storage, ua_agent, "fn:changes")
        g_target_2 = give_one_use_tool(storage, ua_agent, "fn:model_choice")
        orig_decide_held = access_runtime.decide_held_change

        created_blocks: list[Any] = []

        def _block_then_decide_held(agent: Any, **kwargs: Any) -> Any:
            created_blocks.append(
                access_runtime.runtime_requests(agent).block(
                    OWNER,
                    subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                    target=TargetRefV1(kind=TargetKind.TOOL, id="fn:model_choice"),
                    reason="Blocked mid-flight",
                )
            )
            return orig_decide_held(agent, **kwargs)

        monkeypatch.setattr(access_runtime, "decide_held_change", _block_then_decide_held)
        before_reqs = len(AccessRepository(storage).list_requests(TEAM))
        res_blocked = changes_provider._decide_and_apply("chg-blocked", "go", _FakeContext("tu-blk", "chg-blocked"), False)
        monkeypatch.setattr(access_runtime, "decide_held_change", orig_decide_held)
        assert isinstance(res_blocked, dict) and res_blocked["status"] == "access_denied"
        assert len(AccessRepository(storage).list_requests(TEAM)) == before_reqs
        assert AccessRepository(storage).get(g_changes_2.grant_id).uses_remaining == 1
        assert AccessRepository(storage).get(g_target_2.grant_id).uses_remaining == 1

        # Remove the block so we can test the concurrent-exhaustion fallback next.
        for blk in created_blocks:
            AccessRepository(storage).revoke(blk.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW)

        # 3. Concurrent call spends the one-time target grant after submit_change said already_held ->
        # falls back to submit_change and opens an Inbox request with no apply and fn:changes unspent.
        def _spend_target_then_decide(agent: Any, **kwargs: Any) -> Any:
            AccessRepository(storage).consume(g_target_2.grant_id, at=NOW)
            return orig_decide_held(agent, **kwargs)

        monkeypatch.setattr(access_runtime, "decide_held_change", _spend_target_then_decide)
        with pytest.raises(_InterruptStop) as exc_fallback:
            changes_provider._decide_and_apply("chg-race", "go", _FakeContext("tu-race", "chg-race"), False)
        monkeypatch.setattr(access_runtime, "decide_held_change", orig_decide_held)
        assert exc_fallback.value.reason["access_request_id"]
        assert AccessRepository(storage).get(g_changes_2.grant_id).uses_remaining == 1
        assert all(cid != "chg-race" for cid, _ in applied_calls)

        # 4. C02 action_digest binding inside apply_change (decide_call_and_claim_change):
        # approve chg-race, replace fn:changes with a digest-bound one-time grant, verify mismatch refuses
        # without spending or claiming, and exact match consumes and claims atomically.
        AccessRepository(storage).revoke(
            g_changes_2.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=NOW
        )
        race_req_id = exc_fallback.value.reason["access_request_id"]
        access_runtime.runtime_requests(ua_agent).decide(race_req_id, OWNER, AccessReviewChoice.APPROVE)

        catalog = access_runtime.runtime_access(ua_agent).catalog
        apply_res = catalog.resolve_function("apply_change", {"change_id": "chg-race", "reason": "go"})
        expected_digest = compute_action_digest(
            tool_id=apply_res.tool_id,
            operation=apply_res.operation,
            level=apply_res.level.value,
            arguments={"change_id": "chg-race", "reason": "go"},
        )
        wrong_digest = compute_action_digest(
            tool_id=apply_res.tool_id,
            operation=apply_res.operation,
            level=apply_res.level.value,
            arguments={"change_id": "chg-other", "reason": "go"},
        )
        g_wrong = AccessRepository(storage).create(
            GrantV1(
                grant_id="g_c02_wrong",
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:changes"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=ua_agent.work_id,
                uses_remaining=1,
                for_person_id=OWNER.person_id,
                action_digest=wrong_digest,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
            )
        )
        denied_c02 = changes_provider._decide_and_apply(
            "chg-race", "go", _FakeContext("tu-race", "chg-race", resume=True), False
        )
        assert isinstance(denied_c02, dict) and denied_c02["status"] == "access_denied"
        assert AccessRepository(storage).get(g_wrong.grant_id).uses_remaining == 1
        assert AccessRepository(storage).get_request(race_req_id).applied_at_utc is None

        # Matching digest applies, consumes the matching grant, and claims the approval.
        g_right = AccessRepository(storage).create(
            GrantV1(
                grant_id="g_c02_right",
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{WORKER_TYPE}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:changes"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=ua_agent.work_id,
                uses_remaining=1,
                for_person_id=OWNER.person_id,
                action_digest=expected_digest,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=NOW,
            )
        )
        ok_c02 = changes_provider._decide_and_apply(
            "chg-race", "go", _FakeContext("tu-race", "chg-race", resume=True), False
        )
        assert isinstance(ok_c02, changes_provider._Applied)
        assert AccessRepository(storage).get(g_right.grant_id).uses_remaining == 0
        assert AccessRepository(storage).get(g_wrong.grant_id).uses_remaining == 1
        assert AccessRepository(storage).get_request(race_req_id).applied_at_utc is not None
    finally:
        set_agent_ref(None)
