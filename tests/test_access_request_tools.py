"""The agent access tools and the pause and resume around a request.

Real Cedar, SQLite and TaskManager. Covers: a request that waits pauses the
tool with an access interrupt, a resumed call finds its own request instead of
asking again, an automatic hand-down returns at once, access already held,
authorization off, giving/restricting/revoking and listing; the interrupt
waits locally with a blocker instead of asking the requester; a decision
resumes a live turn through its interrupt or, after a restart, from a
directive; and a request is withdrawn when its task ends first.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from strands.interrupt import Interrupt, InterruptException

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from access_control.starter_profiles import apply_starter_profile
from custom_agents import access_request_runtime, access_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.protocol1_control_work import DecodedAccessDecision
from custom_agents.task_human_interaction_blockers import get_human_interaction_blocker
from runtime_settings.task_blocker_rules import ACCESS_REQUEST_BLOCKER
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import (
    INTERRUPT_REQUEST_EVENT,
    INTERRUPT_WAITS_ON_REQUESTER_KEY,
    send_interrupt_request_for_result,
)
from custom_messages.contracts.access_v2 import (
    AccessRequestStatus,
    AccessReviewChoice,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import ACCESS_REQUEST_INTERRUPT_KIND, Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.providers import access as tools
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.task_work_support import acting_as, bind_turn, set_agent_ref

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-1"
OWNER = PersonPrincipal("user-1", TEAM, ("owner",))
MEMBER = PersonPrincipal("user-2", TEAM, ("member",))

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


class Context:
    """A Strands tool context: one tool call, answered interrupts by name."""

    def __init__(self, tool_use_id: str = "tooluse-1") -> None:
        self.tool_use = {"toolUseId": tool_use_id, "name": "request_access"}
        self.responses: dict[str, object] = {}
        self.raised: list[dict] = []

    def interrupt(self, name: str, reason=None):
        if name in self.responses:
            return self.responses[name]
        self.raised.append(reason)
        raise InterruptException(Interrupt(id=f"interrupt-{name}", name=name, reason=reason))


@pytest.fixture
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    forget_task_context_keys()
    set_agent_ref(None)


def _decoded_decision(request_id: str, task_id: str, state: str = "granted") -> DecodedAccessDecision:
    return DecodedAccessDecision(
        request_id=request_id,
        task_id=task_id,
        state=state,
        level="write" if state == "granted" else None,
        lifetime="until_revoked" if state == "granted" else None,
        expires_at=None,
        note=None,
        withdrawn_by=None,
        refused_code="invalid_target" if state == "refused" else None,
        refused_message="refused" if state == "refused" else None,
        decider=None,
        sender_agent_id=None,
        sender_runtime="team-services-1",
        sender_is_team_services=True,
        expires_at_frame=datetime.now(timezone.utc) + timedelta(days=7),
    )


def a_request(person: PersonPrincipal = OWNER):
    """A person's request: the gateway-signed context every task of the request carries."""

    return signed_task_token(person.person_id, team_id=TEAM, roles=person.roles)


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
        should_exit=asyncio.Event(),
        logger=logging.getLogger(f"test.{agent_type}"),
        stores=AgentStoreRegistry(),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        continue_pending_work=AsyncMock(),
    )
    return agent


def owner_service(storage) -> AccessService:
    return AccessService(
        store=AccessRepository(storage), catalog=load_catalog(None), cedar=CedarAccessClient(binary=str(BINARY)), team_id=TEAM
    )


def call(tool, **kwargs) -> dict:
    return json.loads(tool(**kwargs))


def test_a_waiting_request_pauses_and_the_resumed_call_returns_the_decision(storage, tmp_path) -> None:
    worker = make_agent(storage, tmp_path)
    set_agent_ref(worker)
    context = Context()

    with pytest.raises(InterruptException):
        tools.request_access(tool_id="fn:schedules", level="write", reason="Track the report", tool_context=context)
    [reason] = context.raised
    assert reason["kind"] == ACCESS_REQUEST_INTERRUPT_KIND and "Schedules" in reason["summary"]
    requests = access_runtime.runtime_requests(worker)
    request = requests.service.store.get_request(reason["access_request_id"])
    assert request.status is AccessRequestStatus.WAITING and request.conversation_id == "conv-1"

    requests.decide(request.request_id, OWNER, AccessReviewChoice.APPROVE_TASK)
    context.responses[tools.ACCESS_REQUEST_INTERRUPT_NAME] = access_request_runtime.decision_response(
        requests.service.store.get_request(request.request_id)
    )
    result = call(tools.request_access, tool_id="fn:schedules", level="write", reason="Track the report", tool_context=context)

    assert result["status"] == "granted" and "this task only" in result["message"]
    assert len(requests.service.store.list_requests(TEAM)) == 1, "the resumed call did not ask again"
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
    from ua_kernel.access_tool_names import ACCESS_TOOL_NAMES

    assert "give_access" not in ACCESS_TOOL_NAMES


@pytest.mark.asyncio
async def test_an_access_interrupt_waits_here_and_a_decision_resumes_the_task(storage, tmp_path) -> None:
    worker = make_agent(storage, tmp_path)
    worker.mid_turn_steering = {}
    worker.runtime_housekeeping.agent_id_by_name = {}
    worker.named_agent_type_queue_map = {}
    worker.logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    worker.team_comms = SimpleNamespace(send_message=AsyncMock())
    set_agent_ref(worker)
    context = Context()
    with pytest.raises(InterruptException) as raised:
        await asyncio.to_thread(
            tools.request_access, tool_id="fn:schedules", level="write", reason="Track", tool_context=context
        )
    request_id = context.raised[0]["access_request_id"]
    manager = worker.task_manager
    task_id = worker.test_task_id
    info = manager.get_task_info(task_id)

    # Scheduled work has no requester route; an access wait needs none.
    bind_turn(info.task.task_id)
    await send_interrupt_request_for_result(
        worker,
        result=SimpleNamespace(interrupts=[raised.value.interrupt]),
        task=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        invoke_kwargs={},
        callback_handler=lambda **_: None,
        full_prompt="",
    )

    worker.team_comms.send_message.assert_not_awaited()
    blocker = get_human_interaction_blocker(manager, task_id)
    assert blocker["kind"] == ACCESS_REQUEST_BLOCKER and blocker["access_request_id"] == request_id
    assert manager.get_task_info(task_id).state == ProgressState.WAITING
    # It waits through its blocker, not on the requester (custom_agents.task_wait_reasons).
    (paused,) = [
        entry.details for entry in manager.get_task_info(task_id).task.execution_history
        if entry.details.get("event") == INTERRUPT_REQUEST_EVENT
    ]
    assert paused[INTERRUPT_WAITS_ON_REQUESTER_KEY] is False

    # A live turn persists its durable recovery directive and stages its interrupt response.
    requests = access_runtime.runtime_requests(worker)
    requests.decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    decision = _decoded_decision(request_id, task_id, "granted")
    outcome = await access_request_runtime.handle_access_decision(worker, decision=decision)
    assert outcome == "resumed_live"
    steering = worker.turn_execution.pending_interrupt_responses[task_id]
    assert steering.interrupt_responses[0]["response"]["status"] == "granted"
    session = worker.turn_execution.interrupted_turn_sessions[task_id]
    assert session.pending_recovery_directive
    assert manager.read_runtime_resume_directive(task_id) == session.pending_recovery_directive
    # Handler returned before the turn; the retained drain runs it.
    worker.continue_pending_work.assert_not_awaited()
    await asyncio.wait_for(worker.pending_work.task, 2)
    worker.continue_pending_work.assert_awaited()

    # After a restart there is no live turn: the task resumes from a byte-identical directive (C04 dedupe).
    worker.turn_execution.interrupted_turn_sessions.clear()
    worker.turn_execution.pending_interrupt_responses.clear()
    worker.continue_pending_work.reset_mock()
    worker.pending_work.task = None
    assert await access_request_runtime.handle_access_decision(worker, decision=decision) == "resumed_from_directive"
    assert get_human_interaction_blocker(manager, task_id) is None
    assert manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    # Byte-identical directive deduplicated to one copy instead of stacking (C04).
    assert manager.read_runtime_resume_directive(task_id) == session.pending_recovery_directive
    # The decision's handler returned before the turn; the retained drain runs it.
    worker.continue_pending_work.assert_not_awaited()
    await asyncio.wait_for(worker.pending_work.task, 2)
    worker.continue_pending_work.assert_awaited()


def test_a_request_is_withdrawn_when_its_task_ends_first(storage, tmp_path) -> None:
    worker = make_agent(storage, tmp_path)
    set_agent_ref(worker)
    access_runtime.AccessDecisionHook(worker)  # registers the task-ended cleanup
    context = Context()
    with pytest.raises(InterruptException):
        tools.request_access(tool_id="fn:schedules", level="write", reason="Track", tool_context=context)

    manager = worker.task_manager
    manager.update_main_task_state(worker.test_task_id, ProgressState.CANCELLED, "2026-09-25T00:00:00+00:00")

    request = access_runtime.runtime_requests(worker).service.store.get_request(context.raised[0]["access_request_id"])
    assert request.status is AccessRequestStatus.WITHDRAWN and "cancelled" in request.decision_note


def approved_for_the_task(worker) -> str:
    """The worker asks for access for its task only and the owner approves; returns the grant id."""

    context = Context()
    with pytest.raises(InterruptException):
        tools.request_access(tool_id="fn:schedules", level="write", reason="Track", tool_context=context)
    requests = access_runtime.runtime_requests(worker)
    decided = requests.decide(context.raised[0]["access_request_id"], OWNER, AccessReviewChoice.APPROVE_TASK)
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
    worker.runtime_housekeeping.agent_id_by_name = {}
    worker.named_agent_type_queue_map = {}
    worker.logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    worker.team_comms = SimpleNamespace(send_message=AsyncMock())
    set_agent_ref(worker)
    context = Context()
    with pytest.raises(InterruptException) as raised:
        await asyncio.to_thread(
            tools.request_access, tool_id="fn:schedules", level="write", reason="Track", tool_context=context
        )
    task_id = worker.test_task_id
    info = worker.task_manager.get_task_info(task_id)
    bind_turn(info.task.task_id)
    await send_interrupt_request_for_result(
        worker, result=SimpleNamespace(interrupts=[raised.value.interrupt]), task=info.task,
        msg_header=info.header, msg_meta=info.meta, invoke_kwargs={}, callback_handler=lambda **_: None, full_prompt="",
    )
    return worker, context.raised[0]["access_request_id"], task_id


def _restarted(worker):
    """The same worker type after a restart: a new agent id holding the same tasks."""
    import asyncio

    restarted = SimpleNamespace(**vars(worker))
    restarted.id = "agent-WebResearchAgent-after-restart"
    restarted.turn_execution.interrupted_turn_sessions = {}
    restarted.should_exit = asyncio.Event()
    restarted.pending_work.task = None
    restarted.continue_pending_work = AsyncMock()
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
    assert worker.task_manager.get_task_info(task_id).state == ProgressState.WAITING
    assert await access_request_runtime.resume_decided_access_waits(restarted, now=30.0) == 0  # paced

    access_runtime.runtime_requests(restarted).decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    assert await access_request_runtime.resume_decided_access_waits(restarted, now=100.0) == 1
    assert get_human_interaction_blocker(worker.task_manager, task_id) is None
    assert worker.task_manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    await asyncio.sleep(0)
    restarted.continue_pending_work.assert_awaited()  # queued, not run inside the scheduler pass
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
async def test_an_approval_refused_when_applied_resumes_the_task_with_the_refusal(
    storage, tmp_path, monkeypatch
) -> None:
    """F9 / R3: a request a person approves but trusted code refuses when applying ends REFUSED.

    The live turn is answered through its interrupt, the resumed request_access
    call returns the refusal with its reason (nothing granted), and after a
    restart the task resumes from a directive that carries the reason. The
    folder check is made to refuse here; the real file-path and spelling
    refusals are covered in tests/test_access_request_apply_refusal.py.
    """

    from access_control.decisions import FolderTargetRefused
    from access_control.requests import REFUSED_WHEN_APPLIED

    reason = "Folder grants only open folders: 'data/reports/q1.csv' is a file."

    def _refuse(self, target, *, for_block=False):
        raise FolderTargetRefused(reason)

    worker, request_id, task_id = await _waiting_on_request(storage, tmp_path)
    monkeypatch.setattr(AccessService, "check_folder_target", _refuse)
    requests = access_runtime.runtime_requests(worker)
    refused = requests.decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    assert refused.status is AccessRequestStatus.REFUSED and refused.apply_error == reason
    assert refused.grant_ids == ()

    # The live turn is answered through its interrupt with the refusal (and durable recovery directive).
    decision = _decoded_decision(request_id, task_id, "refused")
    assert await access_request_runtime.handle_access_decision(worker, decision=decision) == "resumed_live"
    response = worker.turn_execution.pending_interrupt_responses[task_id].interrupt_responses[0]["response"]
    assert response["status"] == "refused" and reason.rstrip(".") in response["reason"]
    await asyncio.wait_for(worker.pending_work.task, 2)

    # The resumed tool call reads the store and returns the refusal; it does not ask again.
    context = Context()
    context.responses[tools.ACCESS_REQUEST_INTERRUPT_NAME] = response
    result = call(tools.request_access, tool_id="fn:schedules", level="write", reason="Track", tool_context=context)
    assert result["status"] == "refused" and result["reason"] == reason and result["grant_ids"] == []
    assert result["message"].startswith(f"{REFUSED_WHEN_APPLIED}: {reason}")
    assert len(requests.service.store.list_requests(TEAM)) == 1
    assert not decide(worker, "create_scheduled_job", {}).allowed

    # After a restart there is no live turn: the directive carries the reason.
    worker.turn_execution.interrupted_turn_sessions.clear()
    worker.turn_execution.pending_interrupt_responses.clear()
    worker.pending_work.task = None
    assert await access_request_runtime.handle_access_decision(worker, decision=decision) == "resumed_from_directive"
    manager = worker.task_manager
    assert get_human_interaction_blocker(manager, task_id) is None
    assert manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    directive = manager.read_runtime_resume_directive(task_id) or ""
    assert '"status": "refused"' in directive and "data/reports/q1.csv" in directive
    await asyncio.wait_for(worker.pending_work.task, 2)


@pytest.mark.asyncio
async def test_a_batch_resumed_after_a_restart_learns_each_decision_and_the_refusal_reason(
    storage, tmp_path, monkeypatch
) -> None:
    """C13: one pause waits on two requests (as a workflow's batch of approvals leaves it); after a
    restart the task resumes from a directive, which must name each request's own outcome and the
    reason of the one refused when applied, so the agent does not ask again for the same target."""

    from access_control.decisions import FolderTargetRefused
    from custom_agents.task_human_interaction_blockers import (
        record_human_interaction_blocker,
    )
    from custom_messages.contracts.task_v1 import ACCESS_REQUEST_IDS_KEY

    reason = "Folder grants only open folders: 'data/reports/q1.csv' is a file."
    worker, granted_id, task_id = await _waiting_on_request(storage, tmp_path)
    second = Context("tooluse-2")
    with pytest.raises(InterruptException):
        await asyncio.to_thread(
            tools.request_access, tool_id="fn:publishing", level="write", reason="Post", tool_context=second
        )
    refused_id = second.raised[0]["access_request_id"]
    manager = worker.task_manager
    blocker = dict(get_human_interaction_blocker(manager, task_id))
    blocker[ACCESS_REQUEST_IDS_KEY] = [granted_id, refused_id]
    record_human_interaction_blocker(manager, task_id, blocker)

    def _refuse_publishing(self, target, *, for_block=False):
        if target.id == "fn:publishing":
            raise FolderTargetRefused(reason)

    monkeypatch.setattr(AccessService, "check_folder_target", _refuse_publishing)
    requests = access_runtime.runtime_requests(worker)
    assert requests.decide(granted_id, OWNER, AccessReviewChoice.APPROVE).status is AccessRequestStatus.GRANTED
    assert requests.decide(refused_id, OWNER, AccessReviewChoice.APPROVE).status is AccessRequestStatus.REFUSED

    worker.turn_execution.interrupted_turn_sessions.clear()  # restarted: no live turn
    decision = _decoded_decision(refused_id, task_id, "refused")
    assert await access_request_runtime.handle_access_decision(worker, decision=decision) == "resumed_from_directive"

    assert get_human_interaction_blocker(manager, task_id) is None
    assert manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    directive = manager.read_runtime_resume_directive(task_id) or ""
    decisions = json.loads(directive[directive.index("Decisions: ") + len("Decisions: "):])
    by_id = {item["access_request_id"]: item for item in decisions}
    assert by_id[granted_id]["status"] == "granted" and "reason" not in by_id[granted_id]
    assert by_id[refused_id]["status"] == "refused" and "data/reports/q1.csv" in by_id[refused_id]["reason"]
    assert "refused when applied only with the corrected target" in directive
    await asyncio.wait_for(worker.pending_work.task, 2)


def test_advance_approval_for_knowledge_pages_is_never_asked_for_one_use() -> None:
    """fn:knowledge_publish counts no one-time grant (access_control.knowledge_publish), so asking for one is refused."""

    from custom_messages.contracts.access_v2 import (
        GrantLifetime,
        TargetKind,
        TargetRefV1,
    )
    from custom_tools.providers.access import _refuse_one_time_only_tool

    publish = TargetRefV1(kind=TargetKind.TOOL, id="fn:knowledge_publish")
    with pytest.raises(ValueError, match="lifetime 'task'"):
        _refuse_one_time_only_tool(publish, GrantLifetime.ONE_TIME)
    for lifetime in (GrantLifetime.TASK, GrantLifetime.UNTIL_REVOKED):
        _refuse_one_time_only_tool(publish, lifetime)
    _refuse_one_time_only_tool(TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"), GrantLifetime.ONE_TIME)


@pytest.mark.asyncio
async def test_a3_missing_access_request_row_resumes_with_note_and_respects_custody(
    storage, tmp_path, monkeypatch, caplog
) -> None:
    """A3: missing access-request rows resume via recovery note once no sibling is WAITING, and never on lost custody."""

    import logging

    from custom_agents.task_human_interaction_blockers import (
        record_human_interaction_blocker,
    )
    from custom_messages.contracts.task_v1 import ACCESS_REQUEST_IDS_KEY

    # 1. Single missing row: lost custody does NOT treat the row as missing; held custody resumes with note.
    worker, request_id, task_id = await _waiting_on_request(storage, tmp_path / "single")
    store = access_runtime.runtime_requests(worker).service.store
    with store._connect() as conn:
        conn.execute("DELETE FROM access_requests WHERE request_id = ?", (request_id,))
        conn.commit()

    real_rebind = access_runtime.rebind_waiting_task_requests
    monkeypatch.setattr(access_runtime, "rebind_waiting_task_requests", lambda *_a, **_k: (None, []))
    worker.runtime_housekeeping.decided_access_check_after = 0.0
    assert await access_request_runtime.resume_decided_access_waits(worker, now=100.0) == 0
    assert worker.task_manager.get_task_info(task_id).state == ProgressState.WAITING
    assert get_human_interaction_blocker(worker.task_manager, task_id) is not None

    monkeypatch.setattr(access_runtime, "rebind_waiting_task_requests", real_rebind)
    worker.runtime_housekeeping.decided_access_check_after = 0.0
    with caplog.at_level(logging.WARNING):
        assert await access_request_runtime.resume_decided_access_waits(worker, now=200.0) == 1
    assert get_human_interaction_blocker(worker.task_manager, task_id) is None
    assert worker.task_manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    directive = worker.task_manager.read_runtime_resume_directive(task_id) or ""
    assert request_id in directive and "no longer exist" in directive
    assert "event=access_request_missing_row" in caplog.text
    assert task_id not in worker.turn_execution.interrupted_turn_sessions
    await asyncio.wait_for(worker.pending_work.task, 2)

    # 2. Batch wait: one deleted row + one WAITING sibling waits until sibling is decided, then resumes with both.
    worker_b, first_id, task_b = await _waiting_on_request(storage, tmp_path / "batch")
    second_ctx = Context("tooluse-batch-2")
    with pytest.raises(InterruptException):
        await asyncio.to_thread(
            tools.request_access, tool_id="fn:publishing", level="write", reason="Post", tool_context=second_ctx
        )
    second_id = second_ctx.raised[0]["access_request_id"]
    mgr_b = worker_b.task_manager
    blocker_b = dict(get_human_interaction_blocker(mgr_b, task_b))
    blocker_b[ACCESS_REQUEST_IDS_KEY] = [first_id, second_id]
    record_human_interaction_blocker(mgr_b, task_b, blocker_b)

    reqs_b = access_runtime.runtime_requests(worker_b)
    with reqs_b.service.store._connect() as conn:
        conn.execute("DELETE FROM access_requests WHERE request_id = ?", (first_id,))
        conn.commit()

    # Sibling second_id is still WAITING -> stays paused.
    worker_b.runtime_housekeeping.decided_access_check_after = 0.0
    assert await access_request_runtime.resume_decided_access_waits(worker_b, now=300.0) == 0
    assert mgr_b.get_task_info(task_b).state == ProgressState.WAITING

    # Decide sibling second_id -> now resumes with both the missing summary and the granted decision.
    assert reqs_b.decide(second_id, OWNER, AccessReviewChoice.APPROVE).status is AccessRequestStatus.GRANTED
    worker_b.runtime_housekeeping.decided_access_check_after = 0.0
    assert await access_request_runtime.resume_decided_access_waits(worker_b, now=400.0) == 1
    assert get_human_interaction_blocker(mgr_b, task_b) is None
    assert mgr_b.get_task_info(task_b).state == ProgressState.ACCEPTED
    directive_b = mgr_b.read_runtime_resume_directive(task_b) or ""
    assert first_id in directive_b
    summaries = json.loads(directive_b[directive_b.index("Decisions: ") + len("Decisions: "):])
    by_id = {item["access_request_id"]: item for item in summaries}
    assert by_id[first_id]["status"] == "missing"
    assert by_id[second_id]["status"] == "granted"
    await asyncio.wait_for(worker_b.pending_work.task, 2)
