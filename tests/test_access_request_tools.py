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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from access_control.starter_profiles import apply_starter_profile
from custom_agents import access_request_runtime, access_runtime, durable_wait_runtime, timed_wait_runtime
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    TIMED_WAIT_BLOCKER,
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
from custom_agents.timed_waits import TIMED_WAIT_KIND
from custom_tools.providers import access as tools
from custom_tools.providers import timed_waits, tool_loading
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


def test_automatic_hand_down_already_held_and_authorization_off(storage, tmp_path) -> None:
    service = owner_service(storage)
    apply_starter_profile(service, OWNER, "trusted", lead_agent_type="TeamArchitect")
    service.cedar.close()
    worker = make_agent(storage, tmp_path)
    set_agent_ref(worker)

    # Web research is standard internet access (decision D14): nothing to ask for.
    web = call(tools.request_access, tool_id="fn:web_research", level="read", reason="Research", tool_context=Context("t0"))
    assert web["status"] == "already_held"

    granted = call(tools.request_access, tool_id="fn:publishing", level="write", reason="Publish", tool_context=Context())
    assert granted["status"] == "granted" and "Retry the call" in granted["message"]
    held = call(tools.request_access, tool_id="fn:publishing", level="write", reason="Publish", tool_context=Context("t2"))
    assert held["status"] == "already_held"
    found = call(tool_loading.find_tools, query="publish")
    assert [t["your_level"] for t in found["tools"] if t["tool_id"] == "fn:publishing"] == ["write"]
    # Discovery recognizes automatic hand-on without creating another grant.
    before = access_runtime.runtime_requests(worker).service.store.version(TEAM)
    [schedules] = [t for t in call(tool_loading.find_tools, query="create_scheduled_job")["tools"]]
    assert schedules["tool_id"] == "fn:schedules" and "create_scheduled_job" in schedules["functions"]
    assert schedules["your_level"] == "full" and schedules["how_to_get"] is None
    assert access_runtime.runtime_requests(worker).service.store.version(TEAM) == before
    mine = call(tools.list_my_access)
    [published] = [a for a in mine["access"] if a["target"] == "fn:publishing"]
    assert published["from"] == "user-1 → TeamArchitect → WebResearchAgent"

    set_agent_ref(make_agent(storage, tmp_path, agent_type="OtherAgent", enabled=False))
    off = call(tools.request_access, tool_id="fn:schedules", level="read", reason="x", tool_context=Context("t3"))
    assert off["status"] == "not_needed"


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


def test_a_restriction_in_one_request_leaves_the_persons_other_requests_alone(storage, tmp_path) -> None:
    """The person has two requests open; both use the same worker type."""

    service = owner_service(storage)
    apply_starter_profile(service, OWNER, "trusted", lead_agent_type="TeamArchitect")
    service.cedar.close()
    first, second = a_request(), a_request()
    worker_first = make_agent(storage, tmp_path, request=first, task_id="task-worker-first")
    worker_second = make_agent(storage, tmp_path, request=second, task_id="task-worker-second")
    lead_first = make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True, request=first)
    set_agent_ref(lead_first)

    restricted = call(
        tools.restrict_access,
        agent_type="WebResearchAgent",
        tool_id="fn:schedules",
        operation="create_scheduled_job",
        reason="Only change existing schedules",
    )

    assert restricted["status"] == "restricted"
    assert not decide(worker_first, "create_scheduled_job", {}).allowed
    assert decide(worker_second, "create_scheduled_job", {}).allowed, "the other request is not restricted"
    assert "in this request" in restricted["message"]
    set_agent_ref(worker_second)
    assert call(tools.list_my_access)["restrictions"] == []
    set_agent_ref(worker_first)
    assert [row["grant_id"] for row in call(tools.list_my_access)["restrictions"]] == [restricted["grant_id"]]

    # The team lead working on the second request cannot remove the first request's restriction.
    lead_second = make_agent(
        storage, tmp_path, agent_type="TeamArchitect", lead=True, request=second, task_id="task-lead-second"
    )
    set_agent_ref(lead_second)
    refused = call(tools.revoke_access, grant_id=restricted["grant_id"])
    assert refused["status"] == "refused" and "request you are working on" in refused["reason"]
    assert not decide(worker_first, "create_scheduled_job", {}).allowed


def test_the_team_lead_cannot_revoke_what_it_handed_down_for_another_persons_request(storage, tmp_path) -> None:
    service = owner_service(storage)
    for person in (OWNER, MEMBER):
        apply_starter_profile(service, person, "trusted", lead_agent_type="TeamArchitect")
    service.cedar.close()
    members_request = a_request(MEMBER)
    worker = make_agent(storage, tmp_path, request=members_request)
    assert decide(worker, "create_scheduled_job", {}).allowed
    store = access_runtime.runtime_requests(worker).service.store
    worker_type = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent")
    [handed] = [grant for grant in store.for_subjects(TEAM, [worker_type]) if grant.target.id == "fn:schedules"]
    assert handed.for_person_id == MEMBER.person_id

    # Working on the owner's request, the team lead's type is the giver, but the access is not its to end here.
    set_agent_ref(make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True))
    refused = call(tools.revoke_access, grant_id=handed.grant_id)

    assert refused["status"] == "refused"
    assert store.get(handed.grant_id).status.value == "active"
    assert decide(worker, "create_scheduled_job", {}).allowed

    # Working on the member's request, it may take the access back.
    set_agent_ref(
        make_agent(
            storage, tmp_path, agent_type="TeamArchitect", lead=True, request=members_request, task_id="task-lead-member"
        )
    )
    assert call(tools.revoke_access, grant_id=handed.grant_id)["grant_ids"] == [handed.grant_id]
    assert store.get(handed.grant_id).status.value == "revoked"


@pytest.mark.asyncio
async def test_an_access_request_pause_is_flushed_to_disk_after_its_record_and_waiting_are_saved(
    storage, tmp_path, monkeypatch
) -> None:
    """Lead decision: a person may decide hours later, so the saved pause is flushed once after it commits."""

    from storage import runtime_state_repository
    from storage.runtime_state_repository import SqliteRuntimeStateRepository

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
    store = access_runtime.runtime_requests(worker).service.store
    flushes: list[tuple[str, str, bool]] = []

    def recording_flush(_path: str) -> str | None:
        [row] = SqliteRuntimeStateRepository(str(tmp_path / "manager.db")).load_task_runtime_by_owner(
            manager.identity.owner_agent_id
        )
        payload = json.loads(row.runtime_state_json)
        saved_task = next(item for item in payload["tasks"] if item["task"]["task_id"] == task_id)
        flushes.append((
            saved_task["state"],
            payload["human_interaction_blockers"][task_id]["kind"],
            store.get_request(request_id) is not None,
        ))
        return None

    monkeypatch.setattr(runtime_state_repository, "sync_sqlite_commits_to_disk", recording_flush)
    await durable_wait_runtime.pause_for_durable_wait(
        worker,
        task=info.task,
        msg_meta=info.meta,
        wait_request=pending,
    )

    assert flushes == [(ProgressState.WAITING.value, ACCESS_REQUEST_BLOCKER, True)]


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


@pytest.mark.asyncio
async def test_c01_decision_arriving_before_waiting_persists_resumes_after_flush(storage, tmp_path) -> None:
    """C01: if a reviewer decides before WAITING is persisted, pause_for_durable_wait still wakes the task."""
    worker = make_agent(storage, tmp_path)
    worker._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    set_agent_ref(worker)
    waiting, pending = request_and_wait(worker, tool_id="fn:schedules", level="write", reason="Track")
    request_id = waiting["request_id"]
    manager = worker.task_manager
    task_id = worker.test_task_id
    info = manager.get_task_info(task_id)
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, "2026-09-25T00:00:00+00:00")

    # Reviewer approves AND the live notification fires before the turn persists WAITING.
    access_runtime.runtime_requests(worker).decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    message = AccessRequestResolvedV1(message_id="m-early", team_id=TEAM, request_id=request_id)
    await access_request_runtime.handle_access_request_resolved(worker, message=message)
    # Early notice saw no WAITING task yet; now pause_for_durable_wait commits WAITING + flush and checks.
    await durable_wait_runtime.pause_for_durable_wait(
        worker,
        task=info.task,
        msg_meta=info.meta,
        wait_request=pending,
    )

    assert get_human_interaction_blocker(manager, task_id) is None
    assert manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    directive = manager.read_runtime_resume_directive(task_id)
    assert directive is not None and '"status": "granted"' in directive
    await asyncio.wait_for(worker._pending_work_task, 2)
    worker._continue_pending_work.assert_awaited()


@pytest.mark.asyncio
async def test_c11_long_wait_refused_then_request_access_approved_then_long_wait_pauses_and_resumes(
    storage, tmp_path, monkeypatch
) -> None:
    """C11: long_wait denied -> request_access pauses -> approved -> fresh turn long_wait pauses & wakes on due."""
    from custom_agents import timed_waits as timed_waits_rules

    base = datetime(2026, 9, 25, 10, 0, tzinfo=timezone.utc)
    now = [base]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now[0])

    worker = make_agent(storage, tmp_path)
    worker._logger = SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    worker._wake_scheduler = lambda: None
    set_agent_ref(worker)
    manager = worker.task_manager
    task_id = worker.test_task_id
    info = manager.get_task_info(task_id)
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, base.isoformat())

    # 1. long_wait is initially denied by Cedar.
    assert not decide(worker, "long_wait", {"minutes": 180, "reason": "Wait for batch job"}).allowed

    # 2. Worker asks for fn:long_wait via request_access -> pauses durably.
    waiting, access_pending = request_and_wait(
        worker, tool_id="fn:long_wait", level="write", reason="Wait 3h for batch job"
    )
    request_id = waiting["request_id"]
    await durable_wait_runtime.pause_for_durable_wait(
        worker, task=info.task, msg_meta=info.meta, wait_request=access_pending
    )
    assert get_human_interaction_blocker(manager, task_id)["kind"] == ACCESS_REQUEST_BLOCKER
    assert manager.get_task_info(task_id).state == ProgressState.WAITING

    # 3. Owner approves for the task; resolution wakes the task to ACCEPTED.
    access_runtime.runtime_requests(worker).decide(request_id, OWNER, AccessReviewChoice.APPROVE_TASK)
    await access_request_runtime.handle_access_request_resolved(
        worker,
        message=AccessRequestResolvedV1(message_id="m-lw", team_id=TEAM, request_id=request_id),
    )
    assert manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(manager, task_id) is None

    # 4. On the fresh resumed turn, long_wait is allowed and pauses durably with TIMED_WAIT_BLOCKER.
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, base.isoformat())
    assert decide(worker, "long_wait", {"minutes": 180, "reason": "Wait for batch job"}).allowed
    with task_work(task_id, can_pause=True):
        lw_raw = await timed_waits.long_wait(
            minutes=180, reason="Wait for batch job", tool_context=Context("tu-lw", name="long_wait")
        )
        lw_pending = pending_durable_wait()
    lw_payload = json.loads(lw_raw)
    assert lw_payload["status"] == "waiting" and lw_pending is not None
    assert lw_pending.kind == TIMED_WAIT_KIND
    await durable_wait_runtime.pause_for_durable_wait(
        worker, task=info.task, msg_meta=info.meta, wait_request=lw_pending
    )
    assert get_human_interaction_blocker(manager, task_id)["kind"] == TIMED_WAIT_BLOCKER
    assert manager.get_task_info(task_id).state == ProgressState.WAITING

    # 5. Once due, timed_wait_runtime wakes the task back to ACCEPTED with a timed-wait directive.
    now[0] = base + timedelta(minutes=181)
    assert await timed_wait_runtime.resume_due_timed_waits(worker) == 1
    assert manager.get_task_info(task_id).state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(manager, task_id) is None
    directive = manager.read_runtime_resume_directive(task_id)
    assert directive is not None and "wait" in directive.lower()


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


def test_the_team_lead_ends_task_access_that_no_task_can_use_any_more(storage, tmp_path, caplog) -> None:
    from datetime import datetime, timedelta, timezone

    from custom_messages.contracts.access_v2 import GrantLifetime, GrantV1

    worker = make_agent(storage, tmp_path)
    set_agent_ref(worker)
    running = approved_for_the_task(worker)  # bound to the worker's request, which has not ended
    store = access_runtime.runtime_requests(worker).service.store
    now = datetime.now(timezone.utc)

    def one_task_grant(grant_id: str, task_id: str, created: datetime) -> str:
        store.create(
            GrantV1(
                grant_id=grant_id,
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
                lifetime=GrantLifetime.TASK,
                task_id=task_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=created,
                for_person_id=OWNER.person_id,
            )
        )
        return grant_id

    # Bound to one agent task (before access covered the whole request) that the archive has as finished.
    worker.task_manager.complete_task(worker.test_task_id, "2026-09-25T00:00:00+00:00")
    finished = one_task_grant("grant_finished_task", worker.test_task_id, now)
    # Older than any task context lives, so no task can use it.
    too_old = one_task_grant("grant_too_old", "task_context_gone", now - timedelta(days=8))

    lead = make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True)
    with caplog.at_level("WARNING", logger="custom_agents.access_runtime"):
        access_runtime.AccessDecisionHook(lead)

    assert store.get(finished).status.value == "revoked" and store.get(too_old).status.value == "revoked"
    assert store.get(running).status.value == "active"
    assert "event=task_grant_outlived_task" in caplog.text and "older_than_any_task_context" in caplog.text
    # The check runs once per team lead, not on every hook.
    access_runtime.AccessDecisionHook(lead)
    assert lead._finished_task_grants_checked is True


def test_asking_again_for_more_leaves_one_entry_that_remove_takes_whole(storage, tmp_path) -> None:
    worker = make_agent(storage, tmp_path)
    set_agent_ref(worker)
    requests = access_runtime.runtime_requests(worker)

    def ask_and_approve(tool_use_id: str, level: str, lifetime: str, choice: AccessReviewChoice) -> list[str]:
        waiting, _pending = request_and_wait(
            worker,
            tool_use_id=tool_use_id,
            tool_id="fn:publishing",
            level=level,
            lifetime=lifetime,
            reason="Publish the report",
        )
        return list(requests.decide(waiting["request_id"], OWNER, choice).grant_ids)

    [for_the_task] = ask_and_approve("tooluse-1", "read", "task", AccessReviewChoice.APPROVE_TASK)
    # Kept: the team lead keeps it (and may hand it on); the worker's task gets it from there.
    lead_grant, task_grant = ask_and_approve("tooluse-2", "write", "until_revoked", AccessReviewChoice.APPROVE)

    store = requests.service.store
    assert store.get(for_the_task).status.value == "revoked", "read-and-change for the task replaced read"
    assert store.get(task_grant).parent_grant_id == lead_grant
    assert [grant.grant_id for grant in requests.service.entry_grants(store.get(task_grant))] == [task_grant]
    assert decide(worker, "publish_single_page_site", {}).allowed

    # Removing the team lead's entry ends the worker's access too, even in the running task.
    requests.service.revoke_by_person(OWNER, lead_grant)

    assert store.get(task_grant).status.value == "revoked"
    assert not decide(worker, "publish_single_page_site", {}).allowed


def test_release_and_team_skill_changes_leave_silent_notices(storage, tmp_path) -> None:
    from datetime import datetime, timezone

    from custom_agents.schedule_definition_identity import _notice_release_change
    from custom_messages.contracts.access_v2 import AccessNoticeKind
    from custom_messages.contracts.schedule_worker_v1 import ReleaseDefinitionChangeV1
    from custom_agents.team_skill_changes import notice_team_skill_change

    lead = make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True)
    binding = SimpleNamespace(
        target_agent_type="BackgroundOperationsAgent", schedule_id="sched-1", owner_canonical_user_id="user-1"
    )
    change = ReleaseDefinitionChangeV1(
        changed_at_utc=datetime.now(timezone.utc),
        tools_added=("exa_search",),
        tools_removed=(),
        prompt_changed=True,
        declaration_changed=False,
    )

    _notice_release_change(lead, binding, change)
    notice_team_skill_change(lead, {"skill_name": "weekly-report"}, "installed")

    store = access_runtime.runtime_requests(lead).service.store
    owner_notices = store.notices_for(TEAM, person_id="user-1", roles=("admin", "owner"))
    by_kind = {notice.kind: notice for notice, _read in owner_notices}
    assert set(by_kind) == {AccessNoticeKind.RELEASE_CHANGED, AccessNoticeKind.TEAM_SKILL_CHANGED}
    assert "tools added: exa_search" in by_kind[AccessNoticeKind.RELEASE_CHANGED].summary
    assert by_kind[AccessNoticeKind.TEAM_SKILL_CHANGED].title == "TeamArchitect installed the team skill weekly-report"
    assert store.notices_for(TEAM, person_id="member-9", roles=("member",)) == []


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
async def test_a_notice_reaches_the_restarted_agent_of_the_same_type(storage, tmp_path) -> None:
    worker, request_id, task_id = await _waiting_on_request(storage, tmp_path)
    restarted = _restarted(worker)
    access_runtime.runtime_requests(restarted).decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    message = AccessRequestResolvedV1(message_id="m2", team_id=TEAM, request_id=request_id)
    await access_request_runtime.handle_access_request_resolved(restarted, message=message)
    assert restarted.task_manager.get_task_info(task_id).state == ProgressState.ACCEPTED

    other_type = SimpleNamespace(**vars(restarted))
    other_type.named_agent_type = "PersonalAdminAgent"
    assert access_request_runtime._decided_request(other_type, message) is None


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
async def test_c16_requeued_accepted_task_holding_access_blocker_resumes_once_when_decided(
    storage, tmp_path
) -> None:
    """C16: a task holding an access blocker in ACCEPTED (e.g. re-queued while waiting) resumes once when decided."""

    worker, request_id, task_id = await _waiting_on_request(storage, tmp_path)
    mgr = worker.task_manager
    mgr.update_main_task_state(task_id, ProgressState.ACCEPTED, datetime.now(timezone.utc).isoformat())
    assert list(mgr.task_state.task_queue) == []
    assert get_human_interaction_blocker(mgr, task_id) is not None

    access_runtime.runtime_requests(worker).decide(request_id, OWNER, AccessReviewChoice.APPROVE)
    await access_request_runtime.handle_access_request_resolved(
        worker,
        message=AccessRequestResolvedV1(message_id="m-c16-access", team_id=TEAM, request_id=request_id),
    )

    assert get_human_interaction_blocker(mgr, task_id) is None
    assert mgr.get_task_info(task_id).state == ProgressState.ACCEPTED
    assert list(mgr.task_state.task_queue) == [task_id]
    directive = mgr.read_runtime_resume_directive(task_id) or ""
    assert request_id in directive
    await asyncio.wait_for(worker._pending_work_task, 2)
    worker._continue_pending_work.assert_awaited()


@pytest.mark.asyncio
async def test_c17_wake_up_turn_requesting_second_access_merges_blocker_preserving_earlier_decision(
    storage, tmp_path, caplog
) -> None:
    """C17: R1 decided while wake-up turn is IN_PROGRESS -> turn asks for R2 -> merged blocker [R1, R2]
    reports BOTH R1 and R2 when R2 is decided."""

    import logging

    worker, r1, task_id = await _waiting_on_request(storage, tmp_path)
    mgr = worker.task_manager
    # Wake-up turn starts executing while the task still holds [R1].
    mgr.update_main_task_state(task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())

    # Owner approves R1 while the wake-up turn is executing: notice is deferred while IN_PROGRESS.
    access_runtime.runtime_requests(worker).decide(r1, OWNER, AccessReviewChoice.APPROVE)
    await access_request_runtime.handle_access_request_resolved(
        worker,
        message=AccessRequestResolvedV1(message_id="m-c17-r1", team_id=TEAM, request_id=r1),
    )
    assert mgr.get_task_info(task_id).state == ProgressState.IN_PROGRESS

    # The wake-up turn asks for a second tool (R2) and pauses.
    with acting_as(worker):
        out2 = json.loads(
            tools.request_access(
                level="read",
                reason="Need publishing too",
                tool_context=Context("tu-r2"),
                tool_id="fn:publishing",
            )
        )
        wait_req2 = pending_durable_wait()
    assert out2["status"] == "waiting"
    r2 = out2["request_id"]
    assert wait_req2 is not None

    info = mgr.get_task_info(task_id)
    with caplog.at_level(logging.INFO):
        await durable_wait_runtime.pause_for_durable_wait(
            worker, wait_request=wait_req2, task=info.task, msg_meta=info.meta
        )

    assert "event=durable_wait_access_blockers_merged" in caplog.text
    blocker = get_human_interaction_blocker(mgr, task_id)
    assert blocker is not None and blocker["access_request_ids"] == [r1, r2]
    assert mgr.get_task_info(task_id).state == ProgressState.WAITING

    # Now owner denies R2 -> both R1 and R2 are decided -> resume note reports BOTH!
    access_runtime.runtime_requests(worker).decide(r2, OWNER, AccessReviewChoice.DENY)
    await access_request_runtime.handle_access_request_resolved(
        worker,
        message=AccessRequestResolvedV1(message_id="m-c17-r2", team_id=TEAM, request_id=r2),
    )
    assert get_human_interaction_blocker(mgr, task_id) is None
    assert mgr.get_task_info(task_id).state == ProgressState.ACCEPTED
    directive = mgr.read_runtime_resume_directive(task_id) or ""
    assert r1 in directive and r2 in directive
    assert "granted" in directive and "denied" in directive


@pytest.mark.asyncio
async def test_c22_wake_up_turn_request_access_refuses_when_setup_run_blocker_exists(
    storage, tmp_path
) -> None:
    """C22: while a task already waits for tool setup, request_access refuses in-tool, withdraws
    its Inbox request, leaves the setup-run blocker untouched, and the runtime rejects the pair."""

    from custom_agents.task_human_interaction_blockers import SETUP_RUN_BLOCKER, record_human_interaction_blocker
    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import RunPieceV1, ToolSetupRunV1
    from custom_tools.runtime_context import DurableWaitRequest

    worker = make_agent(storage, tmp_path)
    task_id = worker.test_task_id
    mgr = worker.task_manager
    mgr.get_next_task_to_process()
    mgr.update_main_task_state(task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())
    record_human_interaction_blocker(mgr, task_id, {"kind": SETUP_RUN_BLOCKER, "run_id": "run-keep"})
    run_repository(worker).create(
        ToolSetupRunV1(
            run_id="run-keep",
            team_id=TEAM,
            person_id=OWNER.person_id,
            task_id=task_id,
            agent_id=worker.id,
            agent_type=worker.named_agent_type,
            tool_ids=("cli:github",),
            pieces=(RunPieceV1(piece_id="sign_in", tool_id="cli:github", kind="sign_in", status="waiting", attempt=1),),
        )
    )

    set_agent_ref(worker)
    with acting_as(worker):
        out = json.loads(
            tools.request_access(
                level="read",
                reason="Check schedules",
                tool_context=Context("tu-acc"),
                tool_id="fn:schedules",
            )
        )
        wait_req = pending_durable_wait()
    assert out["status"] == "refused"
    assert "tool setup" in out["reason"].lower()
    assert wait_req is None
    all_inbox = access_runtime.runtime_requests(worker).service.store.list_requests(TEAM)
    pending_inbox = [req for req in all_inbox if req.status == AccessRequestStatus.WAITING]
    assert pending_inbox == [], "refused access request must be withdrawn from Inbox"
    # C28: withdrawal records the refusal's own reason (tool setup), not the question-turn default.
    assert len(all_inbox) == 1
    assert all_inbox[0].status == AccessRequestStatus.WITHDRAWN
    assert "tool setup" in (all_inbox[0].decision_note or "").lower()
    assert "cannot pause" not in (all_inbox[0].decision_note or "").lower()
    assert get_human_interaction_blocker(mgr, task_id) == {"kind": SETUP_RUN_BLOCKER, "run_id": "run-keep"}

    # Defense-in-depth: if an incompatible (tool_setup_run, access_request) ever reached the runtime, it raises.
    info = mgr.get_task_info(task_id)
    with pytest.raises(RuntimeError, match="cannot start"):
        await durable_wait_runtime.pause_for_durable_wait(
            worker,
            wait_request=DurableWaitRequest(
                kind="access_request",
                wait_id="req-impossible",
                reason={"kind": "access_request", "access_request_id": "req-impossible"},
                tool_name="request_access",
            ),
            task=info.task,
            msg_meta=info.meta,
        )
    assert get_human_interaction_blocker(mgr, task_id) == {"kind": SETUP_RUN_BLOCKER, "run_id": "run-keep"}


def test_c18_question_turn_allows_non_waiting_request_access_and_withdraws_waiting_request(
    storage, tmp_path
) -> None:
    """C18: in a non-pausable turn (TaskQuery), already-held and hand-down request_access succeed,
    while a request that would pause withdraws its Inbox request and refuses in plain language."""

    from custom_messages.contracts.access_v2 import GrantV1

    worker = make_agent(storage, tmp_path)
    store = access_runtime.runtime_requests(worker).service.store
    # Give TeamLead a delegable grant on fn:publishing (for OWNER) so hand-down succeeds automatically.
    store.create(
        GrantV1(
            grant_id="grant_lead_pub",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=datetime.now(timezone.utc),
            for_person_id=OWNER.person_id,
            delegation_depth=1,
        )
    )
    # Give worker already-held task-scoped access to fn:web_research.
    store.create(
        GrantV1(
            grant_id="grant_worker_web",
            team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:web_research"),
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=datetime.now(timezone.utc),
            for_person_id=OWNER.person_id,
            task_id=worker.test_task_id,
        )
    )

    set_agent_ref(worker)
    with task_work(worker.test_task_id, can_pause=False):
        held = json.loads(
            tools.request_access(
                level="read",
                reason="Search web",
                tool_context=Context("tu-1"),
                tool_id="fn:web_research",
            )
        )
        assert held["status"] == "already_held"
        assert pending_durable_wait() is None

        handed = json.loads(
            tools.request_access(
                level="read",
                reason="Draft page",
                tool_context=Context("tu-2"),
                tool_id="fn:publishing",
            )
        )
        assert handed["status"] == "granted"
        assert pending_durable_wait() is None

        refused = json.loads(
            tools.request_access(
                level="read",
                reason="Inspect schedules",
                tool_context=Context("tu-3"),
                tool_id="fn:schedules",
            )
        )
        assert refused["status"] == "refused"
        assert "durable wait" not in refused["reason"].lower()
        assert "question" in refused["reason"].lower() or "cannot wait" in refused["reason"].lower()
        assert pending_durable_wait() is None

    # No waiting request left orphaned in the Inbox store!
    requests = store.list_requests(TEAM)
    schedule_reqs = [r for r in requests if r.target.id == "fn:schedules"]
    assert len(schedule_reqs) == 1
    assert schedule_reqs[0].status == AccessRequestStatus.WITHDRAWN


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


@pytest.mark.asyncio
async def test_f2_resume_waiting_task_toctou_does_not_drop_newly_merged_second_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2: _resume_waiting_task and _access_waits bail while IN_PROGRESS, and a suspended
    resume_from_note(wait_id=req1) cannot clear a newly merged [req1, req2] blocker whose wait_id is req2."""

    from datetime import datetime, timezone

    from custom_agents import access_request_runtime, paused_wait_resume
    from custom_agents.task_human_interaction_blockers import (
        ACCESS_REQUEST_BLOCKER,
        get_human_interaction_blocker,
        is_wait_blocker,
    )
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState

    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("agent-lead", "Lead", "team-1", "TeamArchitect")
    task_id = "task-f2-race"
    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Two access waits.")
    assert manager.add_task(task, MessageHeader(from_agent_id="gateway"), MessageMeta(conversation_id="c-1"), owner_person_id="user-1")
    assert manager.get_next_task_to_process() == task_id
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())

    # Task starts with an existing [req1] blocker while wake-up turn is IN_PROGRESS.
    manager.task_state.human_interaction_blockers[task_id] = {
        "kind": ACCESS_REQUEST_BLOCKER,
        "wait_id": "req-1",
        "access_request_id": "req-1",
        "access_request_ids": ["req-1"],
    }
    manager._persist_runtime_state()

    req1 = AccessRequestV1(
        request_id="req-1",
        team_id="team-1",
        kind=AccessRequestKind.ACCESS,
        requester_agent_id="agent-lead",
        requester_agent_type="TeamArchitect",
        person_id="user-1",
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team-1/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="cli:github"),
        level=AccessLevel.READ,
        reason="Need GitHub",
        task_id=task_id,
        status=AccessRequestStatus.GRANTED,
        created_at_utc=datetime.now(timezone.utc),
    )
    agent = SimpleNamespace(
        id="agent-lead",
        named_agent_type="TeamArchitect",
        team_id="team-1",
        task_manager=manager,
    )
    monkeypatch.setattr(paused_wait_resume, "schedule_pending_work", lambda _a: None)

    # 1. While IN_PROGRESS, _access_waits skips the task and _resume_waiting_task bails early.
    assert access_request_runtime._access_waits(agent) == []
    assert await access_request_runtime._resume_waiting_task(agent, req1) is False
    assert get_human_interaction_blocker(manager, task_id) is not None

    # 2. Simulate the exact TOCTOU: task merges [req-1, req-2] with wait_id='req-2' and commits WAITING;
    #    is_wait_blocker and resume_from_note(wait_id='req-1') MUST NOT match or clear the merged blocker!
    merged_blocker = {
        "kind": ACCESS_REQUEST_BLOCKER,
        "wait_id": "req-2",
        "access_request_id": "req-2",
        "access_request_ids": ["req-1", "req-2"],
    }
    manager.task_state.human_interaction_blockers[task_id] = merged_blocker
    manager.update_main_task_state(task_id, ProgressState.WAITING, datetime.now(timezone.utc).isoformat())

    assert is_wait_blocker(merged_blocker, ACCESS_REQUEST_BLOCKER, "req-1") is False
    assert is_wait_blocker(merged_blocker, ACCESS_REQUEST_BLOCKER, "req-2") is True
    assert await paused_wait_resume.resume_from_note(
        agent,
        task_id=task_id,
        kind=ACCESS_REQUEST_BLOCKER,
        wait_id="req-1",
        note="Stale resume for req-1",
        history="Stale resume",
        history_details={"event": "access_request_task_resume"},
    ) is False
    assert manager.get_task_info(task_id).state == ProgressState.WAITING
    assert get_human_interaction_blocker(manager, task_id)["wait_id"] == "req-2"


def test_f7_proposal_resume_directive_distinguishes_applied_failed_and_denied() -> None:
    """F7: decision_response includes applied/apply_error and _resume_directive_with_missing never claims
    failed or denied proposal items were applied."""

    from datetime import datetime, timezone

    from access_control.proposals import ACCESS_PROPOSAL_KIND
    from custom_agents.access_request_runtime import _resume_directive_with_missing, decision_response
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessRequestKind,
        AccessRequestStatus,
        AccessRequestV1,
        ChangeProposalV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )

    now = datetime.now(timezone.utc)
    proposal = ChangeProposalV1(
        change_id="prop-1",
        kind=ACCESS_PROPOSAL_KIND,
        title="Add Portainer tool",
        summary="Add Portainer tool",
        effect=("Add http:portainer",),
        plan_digest="sha256:prop1",
    )

    def _make(status: AccessRequestStatus, *, applied_at=None, apply_error: str = "") -> AccessRequestV1:
        return AccessRequestV1(
            request_id="req-prop-1",
            team_id="team-1",
            kind=AccessRequestKind.CHANGE,
            change=proposal,
            requester_agent_id="agent-lead",
            requester_agent_type="TeamArchitect",
            person_id="user-1",
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="team-1/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:access_proposals"),
            level=AccessLevel.WRITE,
            reason="Add tool",
            task_id="task-1",
            status=status,
            applied_at_utc=applied_at,
            apply_error=apply_error,
            created_at_utc=now,
        )

    applied_req = _make(AccessRequestStatus.GRANTED, applied_at=now)
    assert decision_response(applied_req)["applied"] is True
    assert "apply_error" not in decision_response(applied_req)
    d_applied, missing_applied = _resume_directive_with_missing(SimpleNamespace(), applied_req, ["req-prop-1"])
    assert missing_applied == []
    assert "approved and applied" in d_applied

    failed_req = _make(AccessRequestStatus.GRANTED, applied_at=None, apply_error="broker write failed")
    resp_failed = decision_response(failed_req)
    assert resp_failed["applied"] is False
    assert resp_failed["apply_error"] == "broker write failed"
    d_failed, missing_failed = _resume_directive_with_missing(SimpleNamespace(), failed_req, ["req-prop-1"])
    assert missing_failed == []
    assert "failed or did not complete" in d_failed
    assert "items were not applied" in d_failed
    assert "broker write failed" in d_failed
    assert "have already been applied" not in d_failed

    denied_req = _make(AccessRequestStatus.DENIED)
    assert decision_response(denied_req)["applied"] is False
    d_denied, missing_denied = _resume_directive_with_missing(SimpleNamespace(), denied_req, ["req-prop-1"])
    assert missing_denied == []
    assert "not approved" in d_denied and "nothing was applied" in d_denied
    assert "have already been applied" not in d_denied


def test_waiting_for_task_filters_by_agent_id_or_agent_type_and_orders_deterministically(storage) -> None:
    """C05: waiting_for_task filters optionally by agent_id/agent_type and orders by (created_at, request_id)."""

    from custom_messages.contracts.access_v2 import AccessLevel, AccessRequestV1

    store = AccessRepository(storage)
    t0 = datetime(2026, 12, 3, 5, 0, tzinfo=timezone.utc)

    def _req(
        request_id: str,
        *,
        agent_id: str,
        agent_type: str,
        task_id: str = "task-order",
        created_at: datetime = t0,
        status: AccessRequestStatus = AccessRequestStatus.WAITING,
    ) -> AccessRequestV1:
        return AccessRequestV1(
            request_id=request_id,
            team_id=TEAM,
            requester_agent_id=agent_id,
            requester_agent_type=agent_type,
            person_id=OWNER.person_id,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{agent_type}"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            level=AccessLevel.READ,
            reason="need schedules",
            task_id=task_id,
            work_id=task_id,
            status=status,
            created_at_utc=created_at,
        )

    store.create_request(_req("req_b", agent_id="agent-w2", agent_type="WebResearchAgent", created_at=t0))
    store.create_request(_req("req_a", agent_id="agent-w1", agent_type="WebResearchAgent", created_at=t0))
    store.create_request(
        _req("req_c", agent_id="agent-lead", agent_type="TeamArchitect", created_at=t0 + timedelta(seconds=5))
    )
    store.create_request(
        _req(
            "req_denied",
            agent_id="agent-w1",
            agent_type="WebResearchAgent",
            status=AccessRequestStatus.DENIED,
            created_at=t0 - timedelta(seconds=5),
        )
    )
    store.create_request(_req("req_other_task", agent_id="agent-w1", agent_type="WebResearchAgent", task_id="task-other"))

    assert [r.request_id for r in store.waiting_for_task(TEAM, "task-order")] == ["req_a", "req_b", "req_c"]
    assert [r.request_id for r in store.waiting_for_task(TEAM, "task-order", agent_id="agent-w1")] == ["req_a"]
    assert [r.request_id for r in store.waiting_for_task(TEAM, "task-order", agent_type="WebResearchAgent")] == [
        "req_a",
        "req_b",
    ]
    assert [
        r.request_id
        for r in store.waiting_for_task(TEAM, "task-order", agent_id="agent-w2", agent_type="WebResearchAgent")
    ] == ["req_b"]


@pytest.mark.asyncio
async def test_a1_request_access_crash_window_reuses_waiting_request_and_never_reuses_decided(
    storage, tmp_path: Path, caplog
) -> None:
    """A1: crash after request_access submit before blocker save reuses the WAITING Inbox card on retry."""

    import logging

    from access_control.inbox import StoredAccessInbox
    from access_control.requests import AccessRequests

    signed = a_request()
    worker = make_agent(storage, tmp_path, agent_type="WebResearchAgent", request=signed, task_id="task-a1-req")
    worker.task_manager.get_next_task_to_process()
    worker.task_manager.update_main_task_state(
        "task-a1-req", ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat()
    )
    set_agent_ref(worker)

    # First attempt: submit succeeds and produces a pending durable wait, then process crashes before blocker save.
    with task_work("task-a1-req"):
        first = json.loads(
            tools.request_access._tool_func(
                level="read",
                reason="Initial wording before crash",
                tool_context=Context("tu-a1-1"),
                tool_id="cli:github",
            )
        )
        assert pending_durable_wait() is not None
    assert first["status"] == "waiting"
    req_id = first["request_id"]
    assert get_human_interaction_blocker(worker.task_manager, "task-a1-req") is None

    # Simulate restart on a new worker process id for the same task and agent type.
    worker.id = "agent-WebResearchAgent-restarted"

    # Retry with reworded reason: must reuse the same WAITING request, rebind agent_id, and open no second card.
    with caplog.at_level(logging.INFO, logger="access_control.requests"):
        with task_work("task-a1-req"):
            retried = json.loads(
                tools.request_access._tool_func(
                    level="read",
                    reason="Reworded reason after crash recovery",
                    tool_context=Context("tu-a1-2"),
                    tool_id="cli:github",
                )
            )
            wait_req = pending_durable_wait()
    assert retried["status"] == "waiting"
    assert retried["request_id"] == req_id
    assert wait_req is not None and wait_req.wait_id == req_id
    assert "event=access_request_reused" in caplog.text

    store = AccessRepository(storage)
    all_reqs = store.list_requests(TEAM)
    assert [r.request_id for r in all_reqs] == [req_id]
    assert all_reqs[0].requester_agent_id == "agent-WebResearchAgent-restarted"

    # DurableWaitRefused on a reused request must NOT withdraw the existing WAITING card.
    with task_work("task-a1-req", can_pause=False):
        refused = json.loads(
            tools.request_access._tool_func(
                level="read",
                reason="Retry on unpausable turn",
                tool_context=Context("tu-a1-unpausable"),
                tool_id="cli:github",
            )
        )
    assert refused["status"] == "refused"
    assert store.get_request(req_id).status is AccessRequestStatus.WAITING

    # Different level or different target must create a new request instead of reusing req_id.
    with task_work("task-a1-req"):
        diff_level = json.loads(
            tools.request_access._tool_func(
                level="write",
                reason="Need write access instead",
                tool_context=Context("tu-a1-write"),
                tool_id="cli:github",
            )
        )
    assert diff_level["status"] == "waiting" and diff_level["request_id"] != req_id
    with task_work("task-a1-req"):
        diff_tool = json.loads(
            tools.request_access._tool_func(
                level="read",
                reason="Also need google",
                tool_context=Context("tu-a1-google"),
                tool_id="cli:google",
            )
        )
    assert diff_tool["status"] == "waiting" and diff_tool["request_id"] not in {req_id, diff_level["request_id"]}

    # Pause durably on the reused request and decide it: task must resume cleanly.
    info = worker.task_manager.get_task_info("task-a1-req")
    await durable_wait_runtime.pause_for_durable_wait(
        worker, wait_request=wait_req, task=info.task, msg_meta=info.meta
    )
    assert worker.task_manager.get_task_info("task-a1-req").state == ProgressState.WAITING
    service = access_runtime.runtime_access(worker).service
    people = AccessRequests(service=service, inbox=StoredAccessInbox(store), lead_agent_type="TeamArchitect")
    people.decide(req_id, OWNER, AccessReviewChoice.DENY, note="Not now")
    await access_request_runtime.handle_access_request_resolved(
        worker,
        message=AccessRequestResolvedV1(message_id="m-a1-deny", team_id=TEAM, request_id=req_id),
    )
    assert worker.task_manager.get_task_info("task-a1-req").state == ProgressState.ACCEPTED
    assert get_human_interaction_blocker(worker.task_manager, "task-a1-req") is None

    # A decided (DENIED) request must NEVER be reused: asking again creates a brand-new request.
    with task_work("task-a1-req"):
        after_deny = json.loads(
            tools.request_access._tool_func(
                level="read",
                reason="Ask again after denial",
                tool_context=Context("tu-a1-after-deny"),
                tool_id="cli:github",
            )
        )
    assert after_deny["status"] == "waiting"
    assert after_deny["request_id"] != req_id


def test_f2_crash_with_changed_level_withdraws_earlier_agent_id_card_on_task_end(
    storage, tmp_path
) -> None:
    """F2: ending a task withdraws WAITING cards created by an earlier process id of the same agent type."""

    worker = make_agent(storage, tmp_path, task_id="task-f2-orphan")
    set_agent_ref(worker)
    access_runtime.AccessDecisionHook(worker)

    with task_work(worker.test_task_id, can_pause=True):
        first = json.loads(
            tools.request_access(tool_context=Context("tu-f2-1"), tool_id="fn:schedules", level="read", reason="r1")
        )
    assert first["status"] == "waiting"

    # Simulate crash before blocker save and restart with a new agent id asking for a different level.
    worker.id = "agent-restarted-f2"
    with task_work(worker.test_task_id, can_pause=True):
        second = json.loads(
            tools.request_access(tool_context=Context("tu-f2-2"), tool_id="fn:schedules", level="write", reason="r2")
        )
    assert second["status"] == "waiting"
    assert second["request_id"] != first["request_id"]

    worker.task_manager.update_main_task_state(
        worker.test_task_id, ProgressState.CANCELLED, "2026-09-25T00:00:00+00:00"
    )
    store = AccessRepository(storage)
    assert store.get_request(first["request_id"]).status is AccessRequestStatus.WITHDRAWN
    assert store.get_request(second["request_id"]).status is AccessRequestStatus.WITHDRAWN


def test_f5_f6_request_access_reuse_respects_until_hours_lifetime_and_hand_on(
    storage, tmp_path
) -> None:
    """F5 + F6: request_access reuse distinguishes lifetime kind, UNTIL hours, and lead hand_on."""

    # Lifetime kind: until_revoked vs task -> new card.
    worker = make_agent(storage, tmp_path / "life", task_id="task-f6-life")
    set_agent_ref(worker)
    with task_work(worker.test_task_id, can_pause=True):
        r_revoked = json.loads(
            tools.request_access._tool_func(tool_context=Context("tu-l1"), tool_id="cli:github", level="read", reason="r1")
        )
    with task_work(worker.test_task_id, can_pause=True):
        r_task = json.loads(
            tools.request_access._tool_func(
                tool_context=Context("tu-l2"), tool_id="cli:github", level="read", reason="r2", lifetime="task"
            )
        )
    assert r_revoked["status"] == r_task["status"] == "waiting"
    assert r_task["request_id"] != r_revoked["request_id"]

    # UNTIL hours: same hours reuses; different hours (2 vs 48) makes a new card.
    worker_h = make_agent(storage, tmp_path / "hours", task_id="task-f5-hours")
    set_agent_ref(worker_h)
    with task_work(worker_h.test_task_id, can_pause=True):
        h2_first = json.loads(
            tools.request_access._tool_func(
                tool_context=Context("tu-h1"), tool_id="cli:github", level="read", reason="r1", lifetime="until", hours=2
            )
        )
    worker_h.id = "agent-restarted-hours"
    with task_work(worker_h.test_task_id, can_pause=True):
        h2_retry = json.loads(
            tools.request_access._tool_func(
                tool_context=Context("tu-h2"), tool_id="cli:github", level="read", reason="r2", lifetime="until", hours=2
            )
        )
    assert h2_retry["request_id"] == h2_first["request_id"]
    with task_work(worker_h.test_task_id, can_pause=True):
        h48 = json.loads(
            tools.request_access._tool_func(
                tool_context=Context("tu-h3"), tool_id="cli:github", level="read", reason="r3", lifetime="until", hours=48
            )
        )
    assert h48["status"] == "waiting"
    assert h48["request_id"] != h2_first["request_id"]

    # Lead hand_on: False vs True -> new card.
    lead = make_agent(storage, tmp_path / "handon", agent_type="TeamArchitect", lead=True, task_id="task-f6-handon")
    lead.access_role = "lead"
    set_agent_ref(lead)
    with task_work(lead.test_task_id, can_pause=True):
        no_hand = json.loads(
            tools.request_access._tool_func(tool_context=Context("tu-ho1"), tool_id="cli:github", level="read", reason="r1")
        )
    with task_work(lead.test_task_id, can_pause=True):
        with_hand = json.loads(
            tools.request_access._tool_func(
                tool_context=Context("tu-ho2"), tool_id="cli:github", level="read", reason="r2", hand_on=True
            )
        )
    assert no_hand["status"] == with_hand["status"] == "waiting"
    assert with_hand["request_id"] != no_hand["request_id"]


def test_f10_approval_between_holds_check_and_lookup_never_opens_duplicate_card(
    storage, tmp_path, monkeypatch
) -> None:
    """F10: approval landing between agent_holds check and waiting_for_task returns already_held without a 2nd card."""

    lead = make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True, task_id="task-f10-race")
    set_agent_ref(lead)
    with task_work(lead.test_task_id, can_pause=True):
        first = json.loads(
            tools.request_access._tool_func(tool_context=Context("tu-f10-1"), tool_id="cli:github", level="read", reason="r")
        )
    assert first["status"] == "waiting"
    store = access_runtime.runtime_access(lead).service.store
    orig_waiting = store.waiting_for_task

    def _approve_before_lookup(*args, **kwargs):
        access_runtime.runtime_requests(lead).decide(
            first["request_id"], reviewer=OWNER, choice=AccessReviewChoice.APPROVE, note="ok"
        )
        return orig_waiting(*args, **kwargs)

    monkeypatch.setattr(store, "waiting_for_task", _approve_before_lookup)
    with task_work(lead.test_task_id, can_pause=True):
        second = json.loads(
            tools.request_access._tool_func(tool_context=Context("tu-f10-2"), tool_id="cli:github", level="read", reason="r")
        )
    assert second["status"] == "already_held"
    rows = store.list_requests(TEAM)
    assert [(r.request_id, r.status) for r in rows] == [(first["request_id"], AccessRequestStatus.GRANTED)]
