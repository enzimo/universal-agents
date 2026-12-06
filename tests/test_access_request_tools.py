"""The agent access tools and the durable pause and resume around a request.

Real Cedar, SQLite and TaskManager. Covers: a request that waits records a
durable pause (returning ``status: "waiting"`` without Strands interrupts), an
automatic hand-down returns at once, access already held, authorization off,
giving/restricting/revoking and listing; the pause waits locally with a blocker
instead of asking the requester; a decision resumes the task onto a fresh turn
(including when decided before WAITING flushes, or after a restart); a
refused ``long_wait`` -> ``request_access`` -> approval -> fresh-turn
``long_wait`` pause/resume chain works end-to-end; and a request is withdrawn
when its task ends first.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from access_control.starter_profiles import apply_starter_profile
from custom_agents import access_request_runtime, access_runtime, durable_wait_runtime
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    get_human_interaction_blocker,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import (
    AccessRequestResolvedV1,
    AccessRequestStatus,
    AccessReviewChoice,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import (
    ACCESS_REQUEST_ID_KEY,
    ACCESS_REQUEST_INTERRUPT_KIND,
    Task,
)
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.providers import access as tools
from custom_tools.runtime_context import DurableWaitRequest, pending_durable_wait, task_work
from tests.task_work_support import acting_as, set_agent_ref
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import context_signer, context_verify_keys

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-1"
OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
MEMBER = PersonPrincipal("user-2", TEAM, ("member",))

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


class Context:
    """A Strands tool context carrying one tool call's metadata."""

    def __init__(self, tool_use_id: str = "tooluse-1", name: str = "request_access") -> None:
        self.tool_use = {"toolUseId": tool_use_id, "name": name}


@pytest.fixture
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    access_runtime._runtime_access.cache_clear()
    set_agent_ref(None)


def a_request(person: PersonPrincipal = OWNER):
    """A person's request: the gateway-signed context every task of the request carries."""

    return context_signer().issue(team_id=TEAM, person_id=person.person_id, person_roles=person.roles)


def decide(agent, function, arguments):
    """The access hook's decision for ``agent`` in the task it works on."""

    with acting_as(agent):
        return access_runtime.decide_call(agent, function, arguments)


def make_agent(
    storage, tmp_path: Path, *, agent_type="WebResearchAgent", lead=False, enabled=True, request=None, task_id=None
):
    """An agent running one task of ``request`` (a new request of the owner by default)."""

    # Every agent shares the manager database, as in production.
    manager = TaskManager(db_path=str(tmp_path / "manager.db"))
    manager.set_owner_identity(f"agent-{agent_type}", agent_type, TEAM, agent_type)
    signed = request or a_request()
    meta = MessageMeta(conversation_id="conv-1")
    meta.gateway_context = SimpleNamespace(task_context=signed)
    task_id = task_id or f"task-{agent_type}"
    manager.add_task(Task(task_id=task_id, task_type=MessageMetaType.REQUEST), MessageHeader(), meta, owner_person_id=None)
    agent = SimpleNamespace(
        id=f"agent-{agent_type}",
        name=agent_type,
        named_agent_type=agent_type,
        team_id=TEAM,
        is_team_lead=lead,
        access_role="worker",
        authorization_config={"enabled": enabled, "cedar_binary_path": str(BINARY)},
        task_manager=manager,
        instance_root=None,
        test_task_id=task_id,  # the task the agent is running now
        paused=False,
        is_executing=False,
        main_lane_busy=False,  # the main lane (runtime_hosting.agent_execution)
        _should_exit=asyncio.Event(),
        _pending_work_task=None,
        _continue_pending_work=AsyncMock(),
    )
    return agent


def owner_service(storage) -> AccessService:
    return AccessService(
        store=AccessRepository(storage), catalog=load_catalog(None), cedar=CedarAccessClient(binary=str(BINARY)), team_id=TEAM
    )


def call(tool, **kwargs) -> dict:
    return json.loads(tool(**kwargs))


def request_and_wait(worker, *, tool_use_id: str = "tooluse-1", **kwargs) -> tuple[dict, DurableWaitRequest]:
    """Call ``request_access`` inside a pausable task turn and return ``(payload, pending_wait)``."""

    with task_work(worker.test_task_id, can_pause=True):
        payload = json.loads(tools.request_access(tool_context=Context(tool_use_id), **kwargs))
        pending = pending_durable_wait()
    assert payload["status"] == "waiting", payload
    assert pending is not None and pending.kind == ACCESS_REQUEST_INTERRUPT_KIND
    return payload, pending


def test_a_waiting_request_pauses_durably_and_after_approval_access_is_held(storage, tmp_path) -> None:
    worker = make_agent(storage, tmp_path)
    set_agent_ref(worker)

    waiting, pending = request_and_wait(worker, tool_id="fn:schedules", level="write", reason="Track the report")
    assert "Schedules" in str(pending.reason.get("summary") or "")
    assert pending.reason.get(ACCESS_REQUEST_ID_KEY) == waiting["request_id"]
    requests = access_runtime.runtime_requests(worker)
    request = requests.service.store.get_request(waiting["request_id"])
    assert request.status is AccessRequestStatus.WAITING and request.conversation_id == "conv-1"

    requests.decide(request.request_id, OWNER, AccessReviewChoice.APPROVE_TASK)
    # On the fresh resumed turn, access is already held so no second request is created.
    with task_work(worker.test_task_id, can_pause=True):
        result = call(
            tools.request_access,
            tool_id="fn:schedules",
            level="write",
            reason="Track the report",
            tool_context=Context("tooluse-2"),
        )
        assert pending_durable_wait() is None

    assert result["status"] == "already_held"
    assert len(requests.service.store.list_requests(TEAM)) == 1, "approval left access held without asking again"
    assert decide(worker, "create_scheduled_job", {}).allowed


def test_a_workers_task_gets_what_the_team_lead_may_hand_on_and_restrictions_win(storage, tmp_path) -> None:
    service = owner_service(storage)
    apply_starter_profile(service, OWNER, "trusted", lead_agent_type="TeamArchitect")
    service.cedar.close()
    request = a_request()
    worker = make_agent(storage, tmp_path, request=request)
    set_agent_ref(worker)

    # The first call adds the access to the worker's task: no request, no turn ("access follows the work").
    assert decide(worker, "create_scheduled_job", {}).allowed
    store = access_runtime.runtime_requests(worker).service.store
    worker_type = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent")
    [handed] = [grant for grant in store.for_subjects(TEAM, [worker_type]) if grant.target.id == "fn:schedules"]
    assert handed.lifetime.value == "task" and handed.task_id == access_runtime.verified_context_id(worker)
    assert store.notices_for(TEAM, person_id=OWNER.person_id, roles=OWNER.roles) == [], "added to one task: no notice"

    # The team lead works on the same request the worker's task belongs to.
    lead = make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True, request=request)
    set_agent_ref(lead)
    restricted = call(
        tools.restrict_access,
        agent_type="WebResearchAgent",
        tool_id="fn:schedules",
        operation="create_scheduled_job",
        reason="Only change existing schedules",
    )
    assert restricted["status"] == "restricted"
    assert not decide(worker, "create_scheduled_job", {}).allowed
    assert decide(worker, "update_scheduled_job", {}).allowed
    assert call(tools.revoke_access, grant_id=restricted["grant_id"])["status"] == "revoked"
    assert decide(worker, "create_scheduled_job", {}).allowed
    assert "give_access" not in tools.ACCESS_TOOL_NAMES


@pytest.mark.asyncio
async def test_an_access_wait_pauses_durably_and_a_decision_resumes_a_fresh_turn(storage, tmp_path) -> None:
    worker = make_agent(storage, tmp_path)
    worker.mid_turn_steering = {}
    worker._agent_id_by_name = {}
    worker.named_agent_type_queue_map = {}
    worker._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    worker.team_comms = SimpleNamespace(send_message=AsyncMock())
    set_agent_ref(worker)
    waiting, pending = request_and_wait(worker, tool_id="fn:schedules", level="write", reason="Track")
    request_id = waiting["request_id"]
    manager = worker.task_manager
    task_id = worker.test_task_id
    info = manager.get_task_info(task_id)

    # Scheduled work has no requester route; an access wait needs none.
    await durable_wait_runtime.pause_for_durable_wait(
        worker,
        task=info.task,
        msg_meta=info.meta,
        wait_request=pending,
    )

    worker.team_comms.send_message.assert_not_awaited()
    blocker = get_human_interaction_blocker(manager, task_id)
    assert blocker["kind"] == ACCESS_REQUEST_BLOCKER and blocker["access_request_id"] == request_id
    assert manager.get_task_info(task_id).state == ProgressState.WAITING

    # A decision always resumes the task onto a fresh turn with a resume directive (no live interrupt session).
    requests = access_runtime.runtime_requests(worker)
    requests.decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    message = AccessRequestResolvedV1(message_id="m1", team_id=TEAM, request_id=request_id)
    await access_request_runtime.handle_access_request_resolved(worker, message=message)
    assert get_human_interaction_blocker(manager, task_id) is None
    assert manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    directive = manager.read_runtime_resume_directive(task_id)
    assert directive is not None and "access request" in directive.lower() and '"status": "granted"' in directive
    # The decision's handler returned before the turn; the retained drain runs it.
    worker._continue_pending_work.assert_not_awaited()
    await asyncio.wait_for(worker._pending_work_task, 2)
    worker._continue_pending_work.assert_awaited()


def test_a_request_is_withdrawn_when_its_task_ends_first(storage, tmp_path) -> None:
    worker = make_agent(storage, tmp_path)
    set_agent_ref(worker)
    access_runtime.AccessDecisionHook(worker)  # registers the task-ended cleanup
    waiting, _pending = request_and_wait(worker, tool_id="fn:schedules", level="write", reason="Track")

    manager = worker.task_manager
    manager.update_main_task_state(worker.test_task_id, ProgressState.CANCELLED, "2026-09-25T00:00:00+00:00")

    request = access_runtime.runtime_requests(worker).service.store.get_request(waiting["request_id"])
    assert request.status is AccessRequestStatus.WITHDRAWN and "cancelled" in request.decision_note


def approved_for_the_task(worker) -> str:
    """The worker asks for access for its task only and the owner approves; returns the grant id."""

    waiting, _pending = request_and_wait(worker, tool_id="fn:schedules", level="write", reason="Track")
    requests = access_runtime.runtime_requests(worker)
    decided = requests.decide(waiting["request_id"], OWNER, AccessReviewChoice.APPROVE_TASK)
    [grant_id] = decided.grant_ids
    assert requests.service.store.get(grant_id).status.value == "active"
    return grant_id


def test_access_for_one_task_ends_with_the_task(storage, tmp_path) -> None:
    worker = make_agent(storage, tmp_path)
    set_agent_ref(worker)
    access_runtime.AccessDecisionHook(worker)  # registers the task-ended cleanup
    grant_id = approved_for_the_task(worker)

    manager = worker.task_manager
    manager.update_main_task_state(worker.test_task_id, ProgressState.COMPLETED, "2026-09-25T00:00:00+00:00")

    store = access_runtime.runtime_requests(worker).service.store
    assert store.get(grant_id).status.value == "revoked"
    [ended] = [event for event in store.events(TEAM, grant_id=grant_id) if event.kind == "grant_revoked"]
    # Bound to the request (its signed context), which ends with the request's first task.
    assert ended.detail == {"ended_with_task": access_runtime.verified_context_id(worker)}
    assert ended.actor.kind.value == "team"


async def _waiting_on_request(storage, tmp_path):
    """A worker whose task waits on its access request, as request_access leaves it."""
    worker = make_agent(storage, tmp_path)
    worker.mid_turn_steering = {}
    worker._agent_id_by_name = {}
    worker.named_agent_type_queue_map = {}
    worker._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    worker.team_comms = SimpleNamespace(send_message=AsyncMock())
    set_agent_ref(worker)
    waiting, pending = request_and_wait(worker, tool_id="fn:schedules", level="write", reason="Track")
    task_id = worker.test_task_id
    info = worker.task_manager.get_task_info(task_id)
    await durable_wait_runtime.pause_for_durable_wait(
        worker, task=info.task, msg_meta=info.meta, wait_request=pending
    )
    return worker, waiting["request_id"], task_id


def _restarted(worker):
    """The same worker type after a restart: a new agent id taking over the saved tasks and custody."""
    import asyncio

    restarted_id = "agent-WebResearchAgent-after-restart"
    manager = TaskManager(storage_settings=worker.task_manager.storage_settings)
    manager.set_owner_identity(restarted_id, worker.named_agent_type, worker.team_id, worker.named_agent_type)
    assert manager.restore_runtime_state_for_owner_ids([worker.id]) is not None
    restarted = SimpleNamespace(**vars(worker))
    restarted.id = restarted_id
    restarted.task_manager = manager
    restarted._should_exit = asyncio.Event()
    restarted._pending_work_task = None
    restarted._continue_pending_work = AsyncMock()
    return restarted


@pytest.mark.asyncio
async def test_a_decision_made_while_the_agent_restarted_still_resumes_its_task(storage, tmp_path) -> None:
    """2026-10-04: the notice went to the old agent id and was never resent, so
    the taken-over task waited forever while the reviewer thought it approved."""
    import asyncio

    worker, request_id, task_id = await _waiting_on_request(storage, tmp_path)
    restarted = _restarted(worker)
    store = access_runtime.runtime_requests(restarted).service.store

    # Still undecided: the request is pointed at the new agent, the task keeps waiting.
    assert await access_request_runtime.resume_decided_access_waits(restarted, now=1.0) == 0
    assert store.get_request(request_id).requester_agent_id == restarted.id
    assert restarted.task_manager.get_task_info(task_id).state == ProgressState.WAITING
    assert await access_request_runtime.resume_decided_access_waits(restarted, now=30.0) == 0  # paced

    access_runtime.runtime_requests(restarted).decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    assert await access_request_runtime.resume_decided_access_waits(restarted, now=100.0) == 1
    assert get_human_interaction_blocker(restarted.task_manager, task_id) is None
    assert restarted.task_manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    await asyncio.sleep(0)
    restarted._continue_pending_work.assert_awaited()  # queued, not run inside the scheduler pass
    assert await access_request_runtime.resume_decided_access_waits(restarted, now=200.0) == 0


@pytest.mark.asyncio
async def test_two_peoples_overlapping_turns_are_each_decided_for_their_own_person(storage, tmp_path) -> None:
    """PR #57 review: the team lead runs two people's parallel requests at once. Each tool call is
    decided by the real access check for the person of the turn's own task
    (``runtime_context.task_work``), never the other turn's, even when the turns interleave."""

    from datetime import datetime, timezone

    from custom_messages.contracts.access_v2 import GrantV1
    from custom_tools.runtime_context import task_work

    member = PersonPrincipal("user-2", TEAM, ("member",))
    lead = make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True, task_id="task-owner")
    member_meta = MessageMeta(conversation_id="conv-2")
    member_meta.gateway_context = SimpleNamespace(task_context=a_request(member))
    lead.task_manager.add_task(
        Task(task_id="task-member", task_type=MessageMetaType.REQUEST), MessageHeader(), member_meta, owner_person_id=None
    )
    # The team lead's lasting access to schedules, for the owner's work only.
    access_runtime.runtime_requests(lead).service.store.create(
        GrantV1(
            grant_id="grant_owner_schedules",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=datetime.now(timezone.utc),
            for_person_id=OWNER.person_id,
        )
    )
    set_agent_ref(lead)
    both_running = asyncio.Barrier(2)

    async def turn(task_id: str) -> list[bool]:
        with task_work(task_id):
            decisions = []
            for _ in range(3):
                await both_running.wait()  # the other turn is in flight too
                decisions.append(access_runtime.decide_call(lead, "create_scheduled_job", {}).allowed)
                await asyncio.sleep(0)
            return decisions

    owner_turn, member_turn = await asyncio.gather(turn("task-owner"), turn("task-member"))

    assert owner_turn == [True, True, True]
    assert member_turn == [False, False, False]


@pytest.mark.asyncio
async def test_c20_llm_turn_executor_pauses_on_request_access_and_resumes_with_decision_note(
    storage, tmp_path
) -> None:
    """C20: end-to-end LLMTurnExecutor + real Strands Agent + ChangesFirstToolExecutor + DurableWaitStopHook
    for request_access -> DurableWaitPaused -> decision notice -> Turn 2 prompt carries the decision note."""

    from collections import deque
    from strands import Agent
    from strands.models import Model
    from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor, DurableWaitStopHook
    from custom_agents.structured_llm_messages import (
        StructuredAgentTurnDecision,
        StructuredTaskPayload,
        TaskResponseAction,
    )
    from custom_tools.runtime_context import DurableWaitPaused
    from tests.test_runtime_owner_boundaries import build_turn_owner

    worker = make_agent(storage, tmp_path)
    task_id = worker.test_task_id
    mgr = worker.task_manager
    mgr.get_next_task_to_process()
    mgr.update_main_task_state(task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())
    info = mgr.get_task_info(task_id)

    turn2_prompts: list[str] = []

    class _ScriptedAccessModel(Model):
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.calls = 0

        def update_config(self, **config) -> None:
            pass

        def get_config(self) -> dict:
            return {"model_id": "scripted-access-model"}

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            self.calls += 1
            if self.mode == "turn1":
                yield {"messageStart": {"role": "assistant"}}
                yield {
                    "contentBlockStart": {
                        "start": {"toolUse": {"toolUseId": "tu-acc-1", "name": "request_access"}}
                    }
                }
                yield {
                    "contentBlockDelta": {
                        "delta": {
                            "toolUse": {
                                "input": json.dumps(
                                    {
                                        "tool_id": "fn:schedules",
                                        "level": "read",
                                        "reason": "Need schedule access",
                                    }
                                )
                            }
                        }
                    }
                }
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                for msg in messages:
                    if msg.get("role") == "user":
                        for blk in msg.get("content", []):
                            if isinstance(blk, dict) and "text" in blk:
                                turn2_prompts.append(blk["text"])
                yield {"messageStart": {"role": "assistant"}}
                yield {
                    "contentBlockDelta": {
                        "delta": {
                            "text": json.dumps(
                                {
                                    "actions": [
                                        {
                                            "action_type": "task_response",
                                            "task": {"answer": "Schedule check complete."},
                                        }
                                    ]
                                }
                            )
                        }
                    }
                }
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}

        async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
            for msg in prompt if isinstance(prompt, list) else []:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    for blk in msg.get("content", []):
                        if isinstance(blk, dict) and "text" in blk:
                            turn2_prompts.append(blk["text"])
            yield {
                "output": StructuredAgentTurnDecision(
                    actions=[
                        TaskResponseAction(
                            task=StructuredTaskPayload(
                                task_type=MessageMetaType.RESPONSE,
                                answer="Schedule check complete.",
                            )
                        )
                    ]
                )
            }

    from custom_agents.default_tools import builtin_tool_catalog

    catalog = builtin_tool_catalog()

    def _make_strands(mode: str) -> Agent:
        return Agent(
            model=_ScriptedAccessModel(mode),
            tools=[tools.request_access],
            tool_executor=ChangesFirstToolExecutor(catalog.record_kind, pauses_turn_of=catalog.pauses_turn),
            hooks=[DurableWaitStopHook()],
            callback_handler=None,
        )

    committed: list[dict] = []
    cleared: list[bool] = []
    current_strands = [_make_strands("turn1")]

    async def _pause(wait_request, task, msg_meta, start_notes=None):
        return await durable_wait_runtime.pause_for_durable_wait(
            worker, wait_request=wait_request, task=task, msg_meta=msg_meta, start_notes=start_notes
        )

    executor, _ = build_turn_owner(
        invoke=lambda *a, **k: None,
        guidance=deque(["", "", "", ""]),
        committed=committed,
        cleared=cleared,
        model=current_strands[0],
        task_operations={
            "get_task_info": mgr.get_task_info,
            "append_history_entry": mgr.append_history_entry,
            "read_runtime_resume_directive": mgr.read_runtime_resume_directive,
            "release_turn_start_notes": lambda notes: None,
            "record_turn_work": lambda *a, **k: None,
        },
        effect_overrides={
            "pause_for_durable_wait": _pause,
        },
    )
    # Swap executor._model to always return current_strands[0]
    executor.model = lambda: current_strands[0]

    set_agent_ref(worker)
    with task_work(task_id):
        res1 = await executor.process_llm_interaction(info.task, info.header, info.meta)

    assert isinstance(res1, DurableWaitPaused)
    assert res1.kind == ACCESS_REQUEST_BLOCKER
    assert committed == [], "pausing turn did not commit a final answer"
    blocker = get_human_interaction_blocker(mgr, task_id)
    assert blocker is not None and blocker["kind"] == ACCESS_REQUEST_BLOCKER
    request_id = blocker["access_request_id"]
    assert mgr.get_task_info(task_id).state == ProgressState.WAITING

    # Approve and deliver resolution notice.
    access_runtime.runtime_requests(worker).decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    await access_request_runtime.handle_access_request_resolved(
        worker,
        message=AccessRequestResolvedV1(message_id="m-c20", team_id=TEAM, request_id=request_id),
    )
    assert get_human_interaction_blocker(mgr, task_id) is None
    assert mgr.get_task_info(task_id).state == ProgressState.ACCEPTED
    assert mgr.get_next_task_to_process() == task_id
    mgr.update_main_task_state(task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())

    # Turn 2 runs on a fresh Strands agent through LLMTurnExecutor and receives the decision note in its prompt.
    current_strands[0] = _make_strands("turn2")
    with task_work(task_id):
        res2 = await executor.process_llm_interaction(info.task, info.header, info.meta)

    assert isinstance(res2, Task) and res2.answer == "done"
    assert len(committed) == 1
    combined_prompt = "\n".join(turn2_prompts)
    assert "Your access request was decided while this task was paused." in combined_prompt
    assert request_id in combined_prompt
    assert "granted" in combined_prompt
