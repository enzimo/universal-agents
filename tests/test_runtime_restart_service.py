"""Supervised runtime restarts applied through apply_change, with real Cedar and storage.

The manager is a real ``TaskManager`` on SQLite and, with
``LIVE_TEST_POSTGRES_DSN``, PostgreSQL; the access store shares its database. It
holds the request that asks for the restart (running), another person's
request (waiting) and work the first one delegated to a specialist, who
reports it in their status.

Covers: a restart pauses until a person approves the exact plan, then the
supervisor accepts the request it writes, and its receipt tells the task that
asked for it what happened (with the approver's note); a denial returns the
note; the approval covers the tasks the restart interrupts, so other state
changes and tasks finishing keep it valid, while a new task the restart would
interrupt is refused, writes nothing, returns the note, and a person is asked
again; the supervisor refuses agent restart requests that record no approval.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from custom_tools.runtime_context import bound_task_id, pending_durable_wait, task_work
from tests.tool_result_support import tool_json

from access_control.entities import PersonPrincipal
from assistant_gateway.config import GatewayInstanceConfig
from custom_agents import access_runtime
from custom_agents.runtime_restart_service import (
    RuntimeRestartService,
    restart_resume_directive,
    restarts_dispatched_for_task,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import AccessRequestStatus, AccessReviewChoice
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.runtime_v1 import RUNTIME_RESTART_REQUEST_SCHEMA_VERSION
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.providers.changes import apply_change
from tests.task_work_support import set_agent_ref
from docker.launch_headless import pop_runtime_restart_request
from storage.config import StorageSettings
from tests.broker_access_support import context_signer, context_verify_keys
from tests.knowledge_support import BACKENDS, knowledge_storage

ROOT = Path(__file__).resolve().parents[1]
CEDAR_BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team_restart"
LEAD_ID = "agent_team_lead"
SPECIALIST_ID = "agent_specialist"
# PostgreSQL runs when LIVE_TEST_POSTGRES_DSN names a server (knowledge_storage).

pytestmark = pytest.mark.skipif(not CEDAR_BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _meta(owner_id: str, task_id: str) -> MessageMeta:
    signed = context_signer().issue(team_id=TEAM, person_id=owner_id, person_roles=("owner",))
    return MessageMeta(
        conversation_id=f"conversation_{task_id}",
        gateway_context=GatewayContext(source="test", task_context=signed, canonical_user_id=owner_id),
    )


def _admit(agent, task_id: str) -> None:
    """A request reaches the manager: a person's message, a scheduled run or a heartbeat item."""

    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=f"Work for {task_id}")
    header = MessageHeader(from_agent_id="gateway")
    assert agent.task_manager.add_task(task, header, _meta(agent.owner_id, task_id), owner_person_id=agent.owner_id)


def _delegate(agent, parent_task_id: str, subtask_id: str) -> None:
    """The manager hands part of a request to the specialist."""

    subtask = Task(
        task_id=subtask_id, parent_task_id=parent_task_id, task_type=MessageMetaType.REQUEST, problem_statement="Part"
    )
    header = MessageHeader(from_agent_id=LEAD_ID, to_routing_path="team_CodeWritingAgent")
    assert agent.task_manager.add_subtask(parent_task_id, subtask, header, _meta(agent.owner_id, subtask_id))


def _set_state(agent, task_id: str, state: ProgressState) -> None:
    assert agent.task_manager.update_main_task_state(task_id, state, _now()), (task_id, state)


def _specialist_status(*, current_task_id: str | None, deferred: int = 1) -> AgentStatus:
    """The specialist's presence report, as the manager keeps it (``known_agents``)."""

    return AgentStatus(
        status_type=MessageMetaType.RESPONSE,
        team_id=TEAM,
        self_id=SPECIALIST_ID,
        named_agent_type="CodeWritingAgent",
        agent_role="Specialist",
        name="Ada",
        is_paused=False,
        is_executing=current_task_id is not None,
        current_task_id=current_task_id,
        current_task_age_seconds=42,
        top_level_queue_depth=0,
        waiting_top_level_task_count=0,
        deferred_message_count=deferred,
        last_seen_at=_now(),
    )


def _report(agent, status: AgentStatus) -> None:
    agent.known_agents.agent_map[SPECIALIST_ID] = status


class _Call:
    """A Strands tool context for one apply_change call; captures durable wait reasons."""

    def __init__(self, tool_use_id: str = "tooluse_restart") -> None:
        self.tool_use = {"toolUseId": tool_use_id, "name": "apply_change"}
        self.reasons: list[dict] = []


def _run_apply(agent, change_id: str, reason: str, call: _Call) -> dict:
    task_id = bound_task_id() or "task_restart"
    with task_work(task_id, can_pause=True):
        result = tool_json(asyncio.run(apply_change._tool_func(change_id, reason, call)))
        wait = pending_durable_wait()
        if wait is not None:
            call.reasons.append(dict(wait.reason))
    return result


def _make_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: StorageSettings | None = None
) -> Iterator[SimpleNamespace]:
    """TeamArchitect with its manager and access store on ``storage`` (the instance's SQLite by default)."""

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    access_runtime._runtime_access.cache_clear()
    root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="runtime-restart-test", instance_root=str(root), team_id=TEAM, timezone="UTC"
    )
    config_path = config.save(root / "instance_config.yaml")
    manager = TaskManager(
        max_queued_top_level_tasks=50,  # as in config.example.yaml
        storage_settings=storage or config.manager_storage_settings,
        logger=logging.getLogger("test.restart"),
    )
    manager.set_owner_identity(LEAD_ID, "TeamArchitect", TEAM, "TeamArchitect")
    lead = SimpleNamespace(
        id=LEAD_ID,
        owner_id=config.user.canonical_user_id,
        team_id=TEAM,
        is_team_lead=True,
        name="TeamArchitect",
        named_agent_type="TeamArchitect",
        access_role="worker",
        authorization_config={"enabled": True, "cedar_binary_path": str(CEDAR_BINARY)},
        instance_config_path=str(config_path),
        instance_root=str(root),
        bootstrap_config={"instance_root": str(root)},
        workspace_dir=str(config.workspace_path),
        task_manager=manager,
        known_agents=SimpleNamespace(agent_map={}),
    )
    # The task that asks for the restart runs; another request waits for its
    # person; the first delegated part of its work to the specialist.
    _admit(lead, "task_restart")
    assert manager.get_next_task_to_process() == "task_restart"
    _set_state(lead, "task_restart", ProgressState.IN_PROGRESS)
    _admit(lead, "task_waiting")
    _set_state(lead, "task_waiting", ProgressState.WAITING)
    _delegate(lead, "task_restart", "task_child")
    _report(lead, _specialist_status(current_task_id="task_child"))
    assert manager.current_task_id == "task_restart"
    # The tool calls below are the restart request's own turn.
    lead.test_task_id = "task_restart"
    set_agent_ref(lead)
    yield lead
    set_agent_ref(None)
    access_runtime._runtime_access.cache_clear()


@pytest.fixture(params=BACKENDS)
def agent(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with knowledge_storage(request.param, tmp_path) as storage:
        yield from _make_agent(tmp_path, monkeypatch, storage)


def _requests_dir(agent) -> Path:
    return Path(agent.instance_root) / "runtime" / "restart_requests"


def _decide(agent, call: _Call, choice: AccessReviewChoice = AccessReviewChoice.APPROVE, note: str = "") -> None:
    requests = access_runtime.runtime_requests(agent)
    owner = PersonPrincipal(agent.owner_id, TEAM, ("owner",))
    requests.decide(call.reasons[0]["access_request_id"], owner, choice, note=note)


def _approve(agent, call: _Call, note: str = "") -> None:
    _decide(agent, call, AccessReviewChoice.APPROVE, note)


def test_a_restart_waits_for_a_person_and_the_supervisor_accepts_it(agent) -> None:
    plan = RuntimeRestartService(agent).stage(scope="manager", reason="Load the new model settings")
    call = _Call()

    waiting = _run_apply(agent, plan["change_id"], "Load the new model settings", call)
    assert waiting["status"] == "waiting", waiting
    assert not list(_requests_dir(agent).glob("*.json")), "nothing restarts before approval"
    request = access_runtime.runtime_requests(agent).service.store.get_request(call.reasons[0]["access_request_id"])
    assert request.change.kind == "runtime_restart" and "manager" in request.change.title
    assert request.change.summary.startswith("Restart ") and "manager" in request.change.summary
    _approve(agent, call, note="Go ahead, nobody is using it now")
    applied = _run_apply(agent, plan["change_id"], "Load the new model settings", _Call("tooluse_restart_resumed"))

    assert applied["status"] == "applied", applied
    assert applied["note"] == "Go ahead, nobody is using it now"
    service = RuntimeRestartService(agent)
    assert service.status(plan["change_id"])["status"] == "requested"
    assert restarts_dispatched_for_task(agent, "task_restart") == []
    assert not list((Path(agent.instance_root) / "runtime/restart-authorization/receipts").glob("*.json"))
    supervisor_request = pop_runtime_restart_request(_requests_dir(agent))
    assert supervisor_request is not None and supervisor_request["scope"] == "manager"
    assert supervisor_request["authority"]["mode"] == "person_approval"
    assert supervisor_request["authority"]["approval"]["access_request_id"] == request.request_id
    assert service.status(plan["change_id"])["status"] == "dispatched"

    # The restart ends this task before the agent reads the result above; the
    # receipt is what restart recovery tells the resumed task.
    [restart] = restarts_dispatched_for_task(agent, "task_restart")
    assert restart.change_id == plan["change_id"] and restart.scope == "manager"
    assert restart.approval_note == "Go ahead, nobody is using it now"
    assert restart.approved_at_utc is not None
    assert restarts_dispatched_for_task(agent, "task_waiting") == []
    directive = restart_resume_directive([restart])
    assert plan["change_id"] in directive and "Go ahead, nobody is using it now" in directive
    assert "Do not stage or apply another restart" in directive


def test_a_denied_restart_returns_the_note(agent) -> None:
    plan = RuntimeRestartService(agent).stage(scope="manager", reason="Reload")
    call = _Call()
    waiting = _run_apply(agent, plan["change_id"], "Reload", call)
    assert waiting["status"] == "waiting", waiting
    _decide(agent, call, AccessReviewChoice.DENY, note="Not during office hours")

    result = _run_apply(agent, plan["change_id"], "Reload", _Call("tooluse_restart_denied"))

    assert result["status"] == "denied" and result["note"] == "Not during office hours"
    assert not list(_requests_dir(agent).glob("*.json"))
    assert restarts_dispatched_for_task(agent, "task_restart") == []


def _ask(agent, change_id: str, *, call_id: str = "tooluse_restart") -> _Call:
    """apply_change asks a person; the task waits for them, as the runtime records it."""

    call = _Call(call_id)
    waiting = _run_apply(agent, change_id, "Reload", call)
    assert waiting["status"] == "waiting", waiting
    _set_state(agent, "task_restart", ProgressState.WAITING)
    return call


def _resume(agent, change_id: str, call: _Call) -> dict:
    """The person decided; the task runs again on a fresh turn and applies the change."""

    _set_state(agent, "task_restart", ProgressState.IN_PROGRESS)
    return _run_apply(agent, change_id, "Reload", _Call(f"{call.tool_use['toolUseId']}_resumed"))


def _published(agent) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(_requests_dir(agent).glob("*.json"))]


def test_a_new_task_the_restart_would_interrupt_needs_a_new_approval(agent) -> None:
    service = RuntimeRestartService(agent)
    plan = service.stage(scope="manager", reason="Reload")
    call = _ask(agent, plan["change_id"])
    _approve(agent, call, note="Only if nothing else is running")
    _admit(agent, "task_scheduled_run")  # a scheduled run arrives and is queued

    status = service.status(plan["change_id"])
    assert status["still_applies"] is False
    assert status["new_interrupted_tasks"] == ["task_scheduled_run"]
    result = _resume(agent, plan["change_id"], call)

    assert result["status"] == "refused", result
    assert "task_scheduled_run" in result["reason"]
    assert result["note"] == "Only if nothing else is running"
    assert _published(agent) == []
    stored = access_runtime.runtime_requests(agent).service.store.get_request(call.reasons[0]["access_request_id"])
    assert stored.applied_at_utc is not None and "task_scheduled_run" in stored.apply_error

    # TeamArchitect stages the restart again; a person is asked again and sees the new task.
    fresh = service.stage(scope="manager", reason="Reload")
    again = _ask(agent, fresh["change_id"], call_id="tooluse_restart_again")
    new_request = access_runtime.runtime_requests(agent).service.store.get_request(
        again.reasons[0]["access_request_id"]
    )
    assert new_request.request_id != stored.request_id
    assert new_request.status is AccessRequestStatus.WAITING
    assert any("task_scheduled_run" in line for line in new_request.change.effect)
    _approve(agent, again)
    assert _resume(agent, fresh["change_id"], again)["status"] == "applied"
    [request] = _published(agent)
    assert request["authority"]["change_id"] == fresh["change_id"]


@pytest.mark.parametrize(
    ("next_task", "applies"),
    [
        ("task_child_next", True),  # the next part of a request the person agreed to interrupt
        ("task_specialist_own", False),  # the specialist's own work, which nobody agreed to
    ],
)
def test_an_all_restart_covers_work_delegated_by_approved_tasks_only(agent, next_task: str, applies: bool) -> None:
    plan = RuntimeRestartService(agent).stage(scope="all", reason="Reload")
    call = _ask(agent, plan["change_id"])
    _approve(agent, call)
    _set_state(agent, "task_child", ProgressState.COMPLETED)
    if next_task == "task_child_next":
        _delegate(agent, "task_restart", next_task)
    _report(agent, _specialist_status(current_task_id=next_task))

    result = _resume(agent, plan["change_id"], call)

    if applies:
        assert result["status"] == "applied", result
    else:
        assert result["status"] == "refused" and next_task in result["reason"], result
        assert _published(agent) == []


def test_the_supervisor_refuses_agent_restarts_without_an_approval(tmp_path: Path) -> None:
    request_dir = tmp_path / "runtime" / "restart_requests"
    request_dir.mkdir(parents=True)
    base = {
        "schema_version": RUNTIME_RESTART_REQUEST_SCHEMA_VERSION,
        "request_id": "restart_0123456789ab",
        "source_task_id": "task_restart",
        "approval_note": "",
        "scope": "manager",
        "reason": "reload",
        "requested_by": "agent_team_lead",
        "authority": {
            "mode": "person_approval",
            "change_id": "runtime_restart_0123456789ab",
            "plan_digest": "a" * 64,
            "runtime_state_digest": "b" * 64,
            "approval": {"mode": "person_approval", "approved_by": "user_1"},
        },
    }
    (request_dir / "restart_a.json").write_text(json.dumps(base), encoding="utf-8")
    agreement_for_person_mode = json.loads(json.dumps(base))
    agreement_for_person_mode["authority"]["approval"] = {"mode": "agreement", "approved_by": "agreement"}
    (request_dir / "restart_b.json").write_text(json.dumps(agreement_for_person_mode), encoding="utf-8")

    assert pop_runtime_restart_request(request_dir) is None, "no access request id, and a mismatched mode"
    assert not list(request_dir.glob("*.json"))


def _dispatch_approved(agent, *, scope: str = "manager", call_id: str = "tooluse_restart") -> dict:
    plan = RuntimeRestartService(agent).stage(scope=scope, reason="Reload saved settings")
    call = _Call(call_id)
    waiting = _run_apply(agent, plan["change_id"], "Reload saved settings", call)
    assert waiting["status"] == "waiting", waiting
    _approve(agent, call, note="Check the saved settings")
    result = _run_apply(agent, plan["change_id"], "Reload saved settings", _Call(f"{call_id}_resumed"))
    assert result["status"] == "applied", result
    return plan


def test_failed_request_publication_leaves_no_dispatch_receipt(agent, monkeypatch) -> None:
    import custom_agents.runtime_restart_service as restart_service
    from access_control.changes import ChangeApproval
    from custom_messages.contracts.access_v2 import ChangeApprovalMode
    from custom_messages.contracts.common_v1 import utc_now

    service = RuntimeRestartService(agent)
    plan = service.stage(scope="all", reason="Reload all processes")
    def fail_publication(*_args, **_kwargs):
        raise OSError("disk write failed")
    monkeypatch.setattr(restart_service, "atomic_write_json", fail_publication)
    with pytest.raises(OSError, match="disk write failed"):
        service.apply(plan["change_id"], ChangeApproval(ChangeApprovalMode.PERSON_APPROVAL, "owner", utc_now()))
    assert not list(_requests_dir(agent).glob("*.json"))
    assert not list((Path(agent.instance_root) / "runtime/restart-authorization/receipts").glob("*.json"))
    assert service.status(plan["change_id"])["status"] == "pending"


def test_supervisor_records_dispatch_before_removing_request_and_does_not_replay(agent, monkeypatch) -> None:
    plan = _dispatch_approved(agent)
    request_path, = _requests_dir(agent).glob("*.json")
    original_payload = request_path.read_text()
    real_unlink = Path.unlink
    def check_receipt_before_unlink(path, *args, **kwargs):
        if path == request_path:
            assert RuntimeRestartService(agent).status(plan["change_id"])["status"] == "dispatched"
            assert restarts_dispatched_for_task(agent, "task_restart")[0].approval_note == "Check the saved settings"
        return real_unlink(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", check_receipt_before_unlink)
    assert pop_runtime_restart_request(_requests_dir(agent)) is not None
    # A supervisor interruption after its receipt write leaves the same
    # request. On startup it must not cause another restart.
    request_path.write_text(original_payload)
    assert pop_runtime_restart_request(_requests_dir(agent)) is None
    assert not request_path.exists()
