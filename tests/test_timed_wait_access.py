"""Access control (A1, C03) and authorization-off (A7, C04) tests for ``wait`` and ``long_wait``.

Uses the real Cedar evaluator (``target/debug/ua-cedar-authorizer``), real
SQLite access/schedule stores, real ``AccessDecisionHook``, real
``ScheduleWorkerService``, and real catalog hydration / ``startup_tools``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from custom_agents import access_runtime
from custom_agents.access_runtime import AccessDecisionHook, decide_call
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.schedule_store import ScheduleStore
from runtime_settings.timed_wait_rules import (
    LONG_WAIT_TOOL_ID,
    LONG_WAIT_TOOL_NAME,
    WAIT_TOOL_ID,
    WAIT_TOOL_NAME,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import (
    utc_now as schedule_utc_now,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ScheduleManagementClass,
)
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_scheduler_token,
    signed_task_token,
    use_broker_authority_verifier,
    use_scheduler_key,
)
from tests.task_work_support import bind_task

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team-timed-wait"
OWNER = PersonPrincipal("usr_owner", TEAM, ("owner", "admin"))
MEMBER = PersonPrincipal("usr_member", TEAM, ("member",))
BASE_TIME = datetime(2026, 11, 26, 12, 0, 0, tzinfo=timezone.utc)

needs_cedar = pytest.mark.skipif(
    not BINARY.is_file(),
    reason="build ua-cedar-authorizer first (cargo build)",
)


@pytest.fixture
def storage(tmp_path: Path):
    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    access_runtime._runtime_access.cache_clear()
    forget_task_context_keys()


def _make_access_agent(
    storage: dict[str, Any],
    *,
    agent_type: str = "WebResearchAgent",
    lead: bool = False,
    role: str = "worker",
    person: str = OWNER.person_id,
    person_roles: tuple[str, ...] = ("owner", "admin"),
    enabled: bool = True,
    task_id: str = "task-1",
    signed_context: Any | None = None,
) -> Any:
    if signed_context is None:
        signed_context = signed_task_token(person, team_id=TEAM, roles=person_roles, root_task_id=task_id)
    meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed_context), conversation_id="conv-1")
    task_manager = SimpleNamespace(
        storage_settings=storage,
        current_task_id=task_id,
        get_task_info=lambda _task_id: SimpleNamespace(meta=meta),
        terminal_callbacks=[],
        release_callbacks=[],
    )
    task_manager.add_task_terminal_callback = task_manager.terminal_callbacks.append
    task_manager.add_task_release_callback = task_manager.release_callbacks.append
    bind_task(task_id)
    return SimpleNamespace(
        id=f"agent-{agent_type}",
        named_agent_type=agent_type,
        team_id=TEAM,
        is_team_lead=lead,
        access_role=role,
        authorization_config={"enabled": enabled, "cedar_binary_path": str(BINARY)},
        task_manager=task_manager,
        instance_root=None,
        logger=logging.getLogger(f"test.{agent_type}"),
        stores=AgentStoreRegistry(),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )


def _service(storage: dict[str, Any]) -> AccessService:
    return AccessService(
        store=AccessRepository(storage),
        catalog=load_catalog(None),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
    )


# -- A1: real Cedar decisions & AccessDecisionHook ------------------------------------------


@needs_cedar
def test_a1_worker_may_call_wait_and_hook_refuses_long_wait_until_granted(storage: dict[str, Any]) -> None:
    worker = _make_access_agent(storage)

    wait_decision = decide_call(worker, WAIT_TOOL_NAME, {"minutes": 5, "reason": "redeploy"})
    assert wait_decision is not None and wait_decision.allowed
    assert wait_decision.tool_id == WAIT_TOOL_ID and wait_decision.level is AccessLevel.READ

    refused = decide_call(worker, LONG_WAIT_TOOL_NAME, {"minutes": 60, "reason": "redeploy"})
    assert refused is not None and not refused.allowed
    assert refused.tool_id == LONG_WAIT_TOOL_ID and refused.level is AccessLevel.WRITE

    hook = AccessDecisionHook(worker)
    registered = object()
    refused_event = SimpleNamespace(
        tool_use={"name": LONG_WAIT_TOOL_NAME, "input": {"minutes": 60, "reason": "redeploy"}},
        cancel_tool=False,
        selected_tool=registered,
    )
    allowed_event = SimpleNamespace(
        tool_use={"name": WAIT_TOOL_NAME, "input": {"minutes": 5, "reason": "redeploy"}},
        cancel_tool=False,
        selected_tool=registered,
    )
    asyncio.run(hook.before_tool_call(refused_event))
    asyncio.run(hook.before_tool_call(allowed_event))

    payload = json.loads(refused_event.cancel_tool)
    assert payload["status"] == "access_denied"
    assert payload["tool_id"] == LONG_WAIT_TOOL_ID
    assert payload["level"] == "write"
    assert "request_access" in payload["next_step"]
    assert f"tool_id='{LONG_WAIT_TOOL_ID}'" in payload["next_step"]
    assert "level='write'" in payload["next_step"]
    assert allowed_event.cancel_tool is False

    # Grant fn:long_wait for this task; both decide_call and the hook now allow it.
    work_id = worker.task_manager.get_task_info("task-1").meta.gateway_context.task_context.bound_to.request_id
    service = _service(storage)
    try:
        service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="grant-long-wait-task",
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
                target=TargetRefV1(kind=TargetKind.TOOL, id=LONG_WAIT_TOOL_ID),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.TASK,
                task_id=work_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=BASE_TIME,
                for_person_id=OWNER.person_id,
            ),
        )
    finally:
        service.cedar.close()

    after_grant = decide_call(worker, LONG_WAIT_TOOL_NAME, {"minutes": 60, "reason": "redeploy"})
    assert after_grant is not None and after_grant.allowed
    granted_event = SimpleNamespace(
        tool_use={"name": LONG_WAIT_TOOL_NAME, "input": {"minutes": 60, "reason": "redeploy"}},
        cancel_tool=False,
        selected_tool=registered,
    )
    asyncio.run(hook.before_tool_call(granted_event))
    assert granted_event.cancel_tool is False


# -- C03: scheduled job access path (SCHEDULE grants + authorize_scheduled_job_access) ------


@needs_cedar
def test_c03_schedule_grant_allows_long_wait_only_in_that_schedules_run(
    storage: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_scheduler_key(monkeypatch)
    # Real schedule rows in the same database so task_identity.job_schedule_id recognizes the job runs.
    store = ScheduleStore(db_path=str(storage.sqlite.path))
    for schedule_id in ("sched_upgrade", "sched_other"):
        store.add(
            ScheduledMessage(
                schedule_id=schedule_id,
                schedule_name=f"Job {schedule_id}",
                management_class=ScheduleManagementClass.USER,
                payload=Task(task_id=f"t-{schedule_id}", task_type=MessageMetaType.REQUEST, problem_statement="Run."),
                payload_header=MessageHeader(from_agent_id="lead", to_routing_path="lead"),
                payload_meta=MessageMeta(
                    to_named_agent_type="WebResearchAgent",
                    gateway_context=GatewayContext(canonical_user_id=OWNER.person_id),
                ),
                interval_ms=86_400_000,
                next_fire_at=(schedule_utc_now() + timedelta(hours=1)).isoformat(),
            ),
            claim_team_id=TEAM,
            claim_named_agent_type="WebResearchAgent",
        )
    service = _service(storage)
    try:
        service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="grant-sched-long-wait",
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.SCHEDULE, id=f"{TEAM}/sched_upgrade"),
                target=TargetRefV1(kind=TargetKind.TOOL, id=LONG_WAIT_TOOL_ID),
                level=AccessLevel.WRITE,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=BASE_TIME,
                for_person_id=OWNER.person_id,
            ),
        )
    finally:
        service.cedar.close()

    sched_ctx = signed_scheduler_token(
        OWNER.person_id,
        team_id=TEAM,
        roles=("owner", "admin"),
        root_task_id="run-1",
        schedule_id="sched_upgrade",
    )
    other_sched_ctx = signed_scheduler_token(
        OWNER.person_id,
        team_id=TEAM,
        roles=("owner", "admin"),
        root_task_id="run-2",
        schedule_id="sched_other",
    )
    chat_ctx = signed_task_token(
        OWNER.person_id,
        team_id=TEAM,
        roles=("owner", "admin"),
        root_task_id="chat-1",
    )

    in_job = _make_access_agent(storage, task_id="run-1", signed_context=sched_ctx)
    assert decide_call(in_job, LONG_WAIT_TOOL_NAME, {"minutes": 60, "reason": "redeploy"}).allowed

    in_other_job = _make_access_agent(storage, task_id="run-2", signed_context=other_sched_ctx)
    assert not decide_call(in_other_job, LONG_WAIT_TOOL_NAME, {"minutes": 60, "reason": "redeploy"}).allowed

    in_chat = _make_access_agent(storage, task_id="chat-1", signed_context=chat_ctx)
    assert not decide_call(in_chat, LONG_WAIT_TOOL_NAME, {"minutes": 60, "reason": "redeploy"}).allowed


# -- A7 & C04: authorization off path -------------------------------------------------------
