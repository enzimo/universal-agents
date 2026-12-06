from __future__ import annotations

from tests.task_work_support import TurnHost
from custom_agents.task_operation_runtime import TaskOperationRuntime

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from assistant_gateway.config import GatewayInstanceConfig
from custom_agents.manager_control_runtime import (
    build_task_progress_response,
    handle_manager_memory_command,
    handle_manager_runtime_work_command,
    handle_manager_schedule_command,
)
from custom_agents.pinned_memory_runtime import (
    PinnedMemoryCommand,
    PinnedMemoryRequestContext,
    PinnedMemoryService,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.control_v1 import (
    ControlInstruction,
    ManagerMemoryCommand,
    ManagerRuntimeWorkCommand,
    PinnedMemoryCommandPayload,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.transport_codec import decode_envelope, encode_envelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import (
    SYSTEM_SCHEDULE_CHANGE_NOT_ALLOWED,
    ManagerScheduleCommand,
    ScheduledMessage,
    schedule_listing_digest,
)
from custom_messages.contracts.task_v1 import Task, TaskProgressStatus
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveHorizon,
    ObjectiveStatus,
    ProgressState,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.contracts.common_v1 import contract_sha256
from storage.pinned_memory_repository import (
    USERMEM_BANK,
    create_pinned_memory_repository,
)
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    context_signer,
    context_verify_keys,
    forget_task_context_keys,
)
from custom_agents import manager_control_runtime


@pytest.fixture(autouse=True)
def _gateway_signing_keys(monkeypatch: pytest.MonkeyPatch):
    """Gateway commands name their person only through a gateway-signed context."""

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    forget_task_context_keys()
    yield
    forget_task_context_keys()


def _signed(context: GatewayContext, *, team_id: str, roles: list[str]) -> GatewayContext:
    """The gateway context with the signed-in person signed, as the gateway sends it."""

    signed = context_signer().issue(
        team_id=team_id, person_id=context.canonical_user_id, person_roles=tuple(roles)
    )
    return context.model_copy(update={"task_context": signed})


class _CaptureComms:
    def __init__(self) -> None:
        self.messages: list[MessageEnvelope] = []

    async def send_message(self, *, message: MessageEnvelope, routing_key: str) -> None:
        self.messages.append(message)


def _config(tmp_path: Path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="manager_control",
        instance_root=str(tmp_path / "instance"),
        team_id="team_control",
        timezone="America/Chicago",
        display_name="Owner",
        initial_user_context="Prefers concise status updates.",
    )
    config.state.storage.sqlite.path = str(tmp_path / "manager.db")
    config.layout.ensure_directories()
    return config


def _bootstrap_agent(config: GatewayInstanceConfig) -> SimpleNamespace:
    repository = create_pinned_memory_repository(config.manager_storage_settings)
    return SimpleNamespace(
        id="manager_1",
        name="Manager",
        is_team_lead=True,
        team_id=config.gateway.team_id,
        instance_root=str(config.instance_root_path),
        workspace_dir=str(config.workspace_path),
        layout=config.layout,
        memory_config=dict(config.agent.memory or {}),
        task_manager=SimpleNamespace(
            operations_runtime=TaskOperationRuntime(),
            storage_settings=config.manager_storage_settings,
            _db_path=config.manager_storage_settings.sqlite_path or "",
        ),
        _pinned_memory_repository=repository,
        _logger=logging.getLogger("test.manager_bootstrap"),
        bootstrap_config={
            "instance_name": config.instance_name,
            "instance_root": str(config.instance_root_path),
            "workspace_dir": str(config.workspace_path),
            "team_id": config.gateway.team_id,
            "canonical_user_id": config.user.canonical_user_id,
            "timezone": config.user.timezone,
            "initial_user_context": config.user.initial_context,
            "heartbeat_enabled": False,
            "heartbeat_source_id": "hb_source_test",
        },
    )


@pytest.mark.asyncio
async def test_manager_memory_command_is_owner_scoped_and_returns_over_nats_contract(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    comms = _CaptureComms()
    agent = _bootstrap_agent(config)
    agent.team_comms = comms
    command = ManagerMemoryCommand(
        command=PinnedMemoryCommandPayload(
            bank="usermem",
            action="create",
            fact_text="Owner-only preference.",
        ),
    )
    meta = MessageMeta(
        msg_correlation_id="corr_1",
        conversation_id="conv_1",
        gateway_context=_signed(
            GatewayContext(canonical_user_id="Owner", session_key="session_1"),
            team_id=config.gateway.team_id,
            roles=["admin"],
        ),
    )
    await handle_manager_memory_command(
        agent,
        command=command,
        msg_header=MessageHeader(
            from_agent_id="gateway", response_routing_key="gateway"
        ),
        msg_meta=meta,
    )

    response = comms.messages[-1].msg_content
    assert isinstance(response, ManagerMemoryCommand)
    assert response.success is True
    assert response.result is not None
    assert response.result.fact is not None
    assert response.result.fact.fact_text == "Owner-only preference."
    assert len(response.result.fact.record_digest) == 64
    assert "metadata" not in response.result.fact.model_dump()
    assert "created_by_id" not in response.result.fact.model_dump()
    assert "User memory saved" in response.rendered_result
    service = PinnedMemoryService(agent._pinned_memory_repository)
    other = service.execute(
        PinnedMemoryCommand(bank=USERMEM_BANK, action="list"),
        context=PinnedMemoryRequestContext(
            team_id=config.gateway.team_id, canonical_user_id="Other"
        ),
    )
    assert other["facts"] == []


@pytest.mark.asyncio
async def test_manager_memory_command_allows_team_read_but_requires_admin_for_mutation(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    comms = _CaptureComms()
    agent = _bootstrap_agent(config)
    agent.team_comms = comms
    header = MessageHeader(
        from_agent_id="gateway",
        response_routing_key="gateway",
    )

    async def invoke(
        *,
        canonical_user_id: str,
        roles: list[str],
        payload: PinnedMemoryCommandPayload,
    ) -> ManagerMemoryCommand:
        request = ManagerMemoryCommand(command=payload)
        await handle_manager_memory_command(
            agent,
            command=request,
            msg_header=header,
            msg_meta=MessageMeta(
                gateway_context=_signed(
                    GatewayContext(
                        canonical_user_id=canonical_user_id,
                        session_key=f"session_{canonical_user_id}",
                    ),
                    team_id=config.gateway.team_id,
                    roles=roles,
                )
            ),
        )
        response = comms.messages[-1].msg_content
        assert isinstance(response, ManagerMemoryCommand)
        return response

    denied_create = await invoke(
        canonical_user_id="Member",
        roles=["member"],
        payload=PinnedMemoryCommandPayload(
            bank="coremem",
            action="create",
            fact_text="Team deploys after smoke tests.",
        ),
    )
    created = await invoke(
        canonical_user_id="Admin",
        roles=["admin"],
        payload=PinnedMemoryCommandPayload(
            bank="coremem",
            action="create",
            fact_text="Team deploys after smoke tests.",
        ),
    )
    listed = await invoke(
        canonical_user_id="Member",
        roles=["member"],
        payload=PinnedMemoryCommandPayload(bank="coremem", action="list"),
    )
    denied_delete = await invoke(
        canonical_user_id="Member",
        roles=["member"],
        payload=PinnedMemoryCommandPayload(
            bank="coremem",
            action="delete",
            memory_id=1,
        ),
    )

    assert denied_create.success is False
    assert denied_create.error_code == "authorization_denied"
    assert denied_create.rendered_result == "team_admin_required"
    assert created.success is True
    assert created.result is not None and created.result.fact is not None
    assert listed.success is True
    assert listed.result is not None
    assert [fact.fact_text for fact in listed.result.facts] == [
        "Team deploys after smoke tests."
    ]
    assert denied_delete.success is False
    assert denied_delete.error_code == "authorization_denied"
    assert denied_delete.rendered_result == "team_admin_required"


@pytest.mark.asyncio
async def test_authenticated_gateway_can_remove_owned_system_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    comms = _CaptureComms()
    agent = _bootstrap_agent(config)
    store = ScheduleStore(storage_settings=config.manager_storage_settings)
    owner = config.user.canonical_user_id
    store.add(
        ScheduledMessage(
            schedule_id="hb_sched_manager_control",
            schedule_name="heartbeat:manager-control",
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER,
            claim_team_id=config.gateway.team_id,
            payload=Task(
                task_type=MessageMetaType.REQUEST,
                problem_statement="Launch heartbeat work.",
            ),
            payload_meta=MessageMeta(
                gateway_context=GatewayContext(
                    canonical_user_id=owner,
                    session_key="session_owner",
                )
            ),
            interval_ms=60_000,
        )
    )
    agent.team_comms = comms
    agent._ensure_schedule_store = lambda: store
    agent._scheduler_wake = SimpleNamespace(set=lambda: None)
    header = MessageHeader(from_agent_id="gateway", response_routing_key="gateway")
    # The manager decides with the verified roles who may change schedules the
    # runtime manages (the real decision is tested in
    # test_gateway_system_schedule_controls); administrators here.
    monkeypatch.setattr(
        manager_control_runtime,
        "_may_change_system_schedules",
        lambda _agent, person: "admin" in person.roles,
    )
    meta = MessageMeta(
        gateway_context=_signed(
            GatewayContext(canonical_user_id=owner, session_key="session_owner"),
            team_id=config.gateway.team_id,
            roles=["member"],
        )
    )
    # The signed person is a member, not an administrator: the manager refuses,
    # even though the person owns the schedule and the record is current.
    current = store.get_scheduled_message("hb_sched_manager_control")
    refused_command = ManagerScheduleCommand(
        action="remove",
        schedule_id="hb_sched_manager_control",
        expected_record_digest=schedule_listing_digest(current),
    )
    await handle_manager_schedule_command(
        agent, command=refused_command, msg_header=header, msg_meta=meta
    )
    refused = comms.messages[-1].msg_content
    assert refused.success is False
    assert refused.message == SYSTEM_SCHEDULE_CHANGE_NOT_ALLOWED
    assert store.get_scheduled_message("hb_sched_manager_control") is not None

    command = ManagerScheduleCommand(
        action="remove",
        schedule_id="hb_sched_manager_control",
        expected_record_digest="b" * 64,
    )
    admin_meta = MessageMeta(
        gateway_context=_signed(
            GatewayContext(canonical_user_id=owner, session_key="session_owner"),
            team_id=config.gateway.team_id,
            roles=["admin"],
        )
    )
    await handle_manager_schedule_command(
        agent,
        command=command,
        msg_header=MessageHeader(
            from_agent_id="gateway",
            response_routing_key="gateway",
        ),
        msg_meta=admin_meta,
    )

    stale_response = comms.messages[-1].msg_content
    assert isinstance(stale_response, ManagerScheduleCommand)
    assert stale_response.success is False
    assert stale_response.message == "schedule_changed"
    unchanged = store.get_scheduled_message("hb_sched_manager_control")
    assert unchanged is not None
    command.expected_record_digest = schedule_listing_digest(unchanged)
    await handle_manager_schedule_command(
        agent,
        command=command,
        msg_header=MessageHeader(
            from_agent_id="gateway",
            response_routing_key="gateway",
        ),
        msg_meta=admin_meta,
    )

    response = comms.messages[-1].msg_content
    assert isinstance(response, ManagerScheduleCommand)
    assert response.success is True
    assert response.message == "schedule_removed"
    assert store.get_scheduled_message("hb_sched_manager_control") is None


@pytest.mark.asyncio
async def test_task_progress_projection_is_owner_session_and_conversation_scoped(
    tmp_path,
) -> None:
    task = Task(
        task_id="task_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Compare cars",
    )
    task.task_state = [(ProgressState.IN_PROGRESS, "2026-07-14T12:00:00+00:00")]
    info = SimpleNamespace(
        task=task,
        state=ProgressState.IN_PROGRESS,
        owner_person_id="Owner",  # recorded at admission (TaskInfo)
        meta=MessageMeta(
            conversation_id="conv_owner",
            gateway_context=GatewayContext(
                canonical_user_id="Owner", session_key="session_owner"
            ),
        ),
    )
    manager = SimpleNamespace(
        id="manager_1",
        name="Manager",
        team_id="team_1",
        task_manager=SimpleNamespace(
            operations_runtime=TaskOperationRuntime(),
            storage_settings=resolve_storage_settings(
                {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "progress.db")}}
            ),
            get_top_level_task_infos=lambda: [info],
            get_task_plan_id=lambda _task_id: None,
            get_plan=lambda _plan_id: None,
            get_subtasks=lambda _task_id: [],
        ),
    )
    request = TaskProgressStatus(
        status_type=MessageMetaType.REQUEST,
        canonical_user_id="Owner",
        session_key="session_owner",
        conversation_id="conv_owner",
    )
    meta = MessageMeta(
        conversation_id="conv_owner",
        gateway_context=GatewayContext(
            canonical_user_id="Owner", session_key="session_owner"
        ),
    )

    matching = await build_task_progress_response(manager, request, meta)
    other_session = await build_task_progress_response(
        manager,
        request.model_copy(update={"session_key": "session_other"}),
        meta.model_copy(
            update={
                "gateway_context": GatewayContext(
                    canonical_user_id="Owner",
                    session_key="session_other",
                )
            }
        ),
    )

    assert matching.status == "active"
    assert matching.root_task_id == "task_root"
    assert other_session.status == "idle"


@pytest.mark.asyncio
async def test_runtime_work_command_cancels_the_complete_owned_execution_graph(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    task_manager = TaskManager(
        storage_settings=config.manager_storage_settings,
        logger=logging.getLogger("test.runtime_work_control"),
    )
    task_manager.set_owner_identity(
        "manager_1",
        "Manager",
        config.gateway.team_id,
        config.gateway.named_agent_type,
    )
    owner_context = GatewayContext(
        canonical_user_id="Owner",
        session_key="session_owner",
    )
    root = Task(
        task_id="task_root",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Complete the owned work.",
    )
    assert task_manager.add_task(
        root,
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
        MessageMeta(
            conversation_id="conv_owner",
            gateway_context=owner_context,
        ),
        owner_person_id="Owner",
    )
    task_manager.update_main_task_state(
        root.task_id,
        ProgressState.IN_PROGRESS,
        "2026-08-23T12:00:00+00:00",
    )
    child = Task(
        task_id="task_child",
        parent_task_id=root.task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Delegated work.",
    )
    assert task_manager.add_subtask(
        root.task_id,
        child,
        MessageHeader(
            from_agent_id="manager_1",
            to_routing_path="worker_exact",
        ),
        MessageMeta(
            to_agent_name="worker_exact",
            to_named_agent_type="WebResearchAgent",
            conversation_id="conv_owner",
            gateway_context=owner_context,
        ),
    )
    other = Task(
        task_id="task_other_user",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Other user's work.",
    )
    assert task_manager.add_task(
        other,
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
        MessageMeta(
            conversation_id="conv_other",
            gateway_context=GatewayContext(
                canonical_user_id="Other",
                session_key="session_other",
            ),
        ),
        owner_person_id="Other",
    )

    comms = _CaptureComms()
    agent = TurnHost(
        id="manager_1",
        name="Manager",
        is_team_lead=True,
        team_id=config.gateway.team_id,
        task_manager=task_manager,
        team_comms=comms,
        named_agent_type_queue_map={
            "WebResearchAgent": "team_control_WebResearchAgent"
        },
        _agent_id_by_name={"worker_exact": "worker_exact"},
        _stop_reasons_by_task_id={},
        _strands_agent=SimpleNamespace(),
        _logger=logging.getLogger("test.runtime_work_control"),
        _ensure_schedule_store=lambda: ScheduleStore(
            storage_settings=config.manager_storage_settings
        ),
        _finalize_conversation_turn=AsyncMock(return_value=None),
    )
    command = ManagerRuntimeWorkCommand(
        action="cancel",
        scope="task",
        target_task_id=child.task_id,
        reason="Operator recovery stop.",
    )

    await handle_manager_runtime_work_command(
        agent,
        command=command,
        msg_header=MessageHeader(
            from_agent_id="gateway",
            response_routing_key="gateway",
        ),
        msg_meta=MessageMeta(
            conversation_id="conv_owner",
            gateway_context=_signed(owner_context, team_id=config.gateway.team_id, roles=["admin"]),
        ),
    )

    response = comms.messages[-1].msg_content
    assert isinstance(response, ManagerRuntimeWorkCommand)
    assert response.success is True
    assert response.message == "runtime_work_cancelled"
    assert len(response.cancellation_receipts) == 1
    receipt = response.cancellation_receipts[0]
    assert receipt.root_task_id == root.task_id
    assert receipt.cancelled_task_count == 2
    assert receipt.stop_signals_sent == 1
    assert receipt.unconfirmed_worker_count == 1
    assert task_manager.get_task_info(root.task_id) is None
    assert task_manager.get_task_info(child.task_id) is None
    assert task_manager.get_task_info(other.task_id) is not None
    assert task_manager.is_execution_cancelled(root.task_id)
    assert task_manager.is_execution_cancelled(child.task_id)
    stop_signals = [
        message.msg_content
        for message in comms.messages
        if isinstance(message.msg_content, ControlInstruction)
    ]
    assert [signal.target_task_id for signal in stop_signals] == [child.task_id]


@pytest.mark.asyncio
async def test_authenticated_objective_pause_disables_future_system_schedule(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    task_manager = TaskManager(
        storage_settings=config.manager_storage_settings,
        logger=logging.getLogger("test.objective_operator_control"),
    )
    task_manager.set_owner_identity(
        "manager_1",
        "Manager",
        config.gateway.team_id,
        config.gateway.named_agent_type,
    )
    owner_context = GatewayContext(
        canonical_user_id="Owner",
        session_key="session_owner",
    )
    source = Task(
        task_id="task_objective_source",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Create durable work.",
    )
    assert task_manager.add_task(
        source,
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(
            conversation_id="conv_owner",
            gateway_context=owner_context,
        ),
        owner_person_id="Owner",
    )
    objective = task_manager.create_objective(
        task_id=source.task_id,
        title="Durable operator-controlled work",
        desired_outcome="Run until explicitly paused.",
        why="This work is scheduled over time.",
        horizon=ObjectiveHorizon.RECURRING,
    )
    assert objective is not None
    assert objective.owner_canonical_user_id == "Owner"
    schedule_store = ScheduleStore(storage_settings=config.manager_storage_settings)
    schedule_store.add(
        ScheduledMessage(
            schedule_id="objective_system_schedule",
            schedule_name="objective:operator-control",
            objective_id=objective.objective_id,
            management_class=ScheduleManagementClass.SYSTEM,
            system_schedule_kind=SystemScheduleKind.OBJECTIVE_WORK_SESSION,
            claim_team_id=config.gateway.team_id,
            claim_named_agent_type=config.gateway.named_agent_type,
            payload=Task(
                task_type=MessageMetaType.REQUEST,
                problem_statement="Advance the Objective.",
            ),
            payload_meta=MessageMeta(gateway_context=owner_context),
            interval_ms=60_000,
        )
    )
    task_manager.link_schedule_to_objective(
        objective.objective_id,
        "objective_system_schedule",
        managed_by_objective=True,
    )
    comms = _CaptureComms()
    wake = SimpleNamespace(set=lambda: None)
    agent = SimpleNamespace(
        id="manager_1",
        name="Manager",
        is_team_lead=True,
        team_id=config.gateway.team_id,
        task_manager=task_manager,
        team_comms=comms,
        _logger=logging.getLogger("test.objective_operator_control"),
        _ensure_schedule_store=lambda: schedule_store,
        _scheduler_wake=wake,
    )
    command = ManagerRuntimeWorkCommand(
        action="pause_objective",
        scope="objective",
        target_objective_id=objective.objective_id,
        expected_objective_digest="b" * 64,
    )

    await handle_manager_runtime_work_command(
        agent,
        command=command,
        msg_header=MessageHeader(
            from_agent_id="gateway",
            response_routing_key="gateway",
        ),
        msg_meta=MessageMeta(gateway_context=_signed(owner_context, team_id=config.gateway.team_id, roles=["admin"])),
    )

    stale_response = comms.messages[-1].msg_content
    assert isinstance(stale_response, ManagerRuntimeWorkCommand)
    assert stale_response.success is False
    assert stale_response.message == "objective_changed"
    unchanged_schedule = schedule_store.get_scheduled_message(
        "objective_system_schedule"
    )
    assert unchanged_schedule is not None
    assert unchanged_schedule.enabled is True

    command.expected_objective_digest = contract_sha256(
        task_manager.get_objective(objective.objective_id).model_dump(mode="json")
    )
    await handle_manager_runtime_work_command(
        agent,
        command=command,
        msg_header=MessageHeader(
            from_agent_id="gateway",
            response_routing_key="gateway",
        ),
        msg_meta=MessageMeta(gateway_context=_signed(owner_context, team_id=config.gateway.team_id, roles=["admin"])),
    )

    response = comms.messages[-1].msg_content
    assert isinstance(response, ManagerRuntimeWorkCommand)
    assert response.success is True
    assert response.objective_status == ObjectiveStatus.PAUSED
    refreshed_objective = task_manager.get_objective(objective.objective_id)
    assert refreshed_objective is not None
    assert refreshed_objective.status == ObjectiveStatus.PAUSED
    assert refreshed_objective.schedule_links[0].disabled_by_objective_pause is True
    refreshed_schedule = schedule_store.get_scheduled_message(
        "objective_system_schedule"
    )
    assert refreshed_schedule is not None
    assert refreshed_schedule.enabled is False


class _GatewayToManager:
    """The gateway's manager commands, delivered to the real manager handler with a gateway-signed context."""

    def __init__(self, agent: SimpleNamespace, comms: _CaptureComms) -> None:
        self.agent = agent
        self.comms = comms

    async def request(self, request):
        person = request.person
        await handle_manager_schedule_command(
            self.agent,
            command=request.command,
            msg_header=MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
            msg_meta=MessageMeta(
                gateway_context=_signed(
                    GatewayContext(canonical_user_id=person.canonical_user_id, session_key=request.session.session_key),
                    team_id=person.team_id,
                    roles=list(person.roles),
                )
            ),
        )
        return decode_envelope(encode_envelope(self.comms.messages[-1])).msg_content


# -- each Objective control is one task operation on the stored record ---------------


def _owned_objective_with_schedule(tmp_path: Path):
    config = _config(tmp_path)
    task_manager = TaskManager(
        storage_settings=config.manager_storage_settings,
        logger=logging.getLogger("test.objective_control_operation"),
    )
    task_manager.set_owner_identity("manager_1", "Manager", config.gateway.team_id, config.gateway.named_agent_type)
    owner_context = GatewayContext(canonical_user_id="Owner", session_key="session_owner")
    source = Task(task_id="task_control_source", task_type=MessageMetaType.REQUEST, problem_statement="Work.")
    assert task_manager.add_task(
        source,
        MessageHeader(from_agent_id="gateway"),
        MessageMeta(conversation_id="conv_owner", gateway_context=owner_context),
        owner_person_id="Owner",
    )
    objective = task_manager.create_objective(
        task_id=source.task_id,
        title="Check every minute",
        desired_outcome="Checked.",
        why="Asked.",
        horizon=ObjectiveHorizon.RECURRING,
    )
    schedule_store = ScheduleStore(storage_settings=config.manager_storage_settings)
    schedule_store.add(
        ScheduledMessage(
            schedule_id="objective_owner_schedule",
            schedule_name="objective:owner",
            objective_id=objective.objective_id,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Check."),
            payload_meta=MessageMeta(gateway_context=owner_context),
            interval_ms=60_000,
        )
    )
    task_manager.link_schedule_to_objective(objective.objective_id, "objective_owner_schedule")
    agent = SimpleNamespace(
        id="manager_1",
        task_manager=task_manager,
        _logger=logging.getLogger("test.objective_control_operation"),
        _ensure_schedule_store=lambda: schedule_store,
        _scheduler_wake=SimpleNamespace(set=lambda: None),
    )
    return task_manager, schedule_store, objective, agent


async def _owner_control(
    agent, objective_id: str, action: str, *, digest: str | None = None, command_id: str | None = None
):
    command = ManagerRuntimeWorkCommand(
        action=action, scope="objective", target_objective_id=objective_id, expected_objective_digest=digest
    )
    if command_id:
        command.command_id = command_id
    response = command.model_copy(deep=True)
    await manager_control_runtime._apply_objective_control(
        agent,
        command=command,
        person=manager_control_runtime.CommandPerson("Owner", agent.task_manager.identity.team_id, ("owner",)),
        response=response,
    )
    return response


@pytest.mark.asyncio
async def test_objective_control_checks_and_changes_in_one_task_operation(tmp_path: Path) -> None:
    """The digest and allowed-action checks see the record the change starts from."""
    task_manager, _schedule_store, objective, agent = _owned_objective_with_schedule(tmp_path)
    digest = contract_sha256(task_manager.get_objective(objective.objective_id).model_dump(mode="json"))
    operations: list[str] = []
    run = task_manager.operations_runtime.run

    async def record(operation, *args, **kwargs):
        target = getattr(operation, "func", operation)
        operations.append(getattr(target, "__name__", str(target)))
        return await run(operation, *args, **kwargs)

    task_manager.operations_runtime.run = record

    response = await _owner_control(agent, objective.objective_id, "pause_objective", digest=digest)

    assert (response.success, response.message) == (True, "objective_paused")
    assert operations == ["_control_objective_in_operation"]


def _fail_first_schedule_switch(schedule_store) -> None:
    """The first schedule switch fails (as when the database is busy); later ones work."""
    switch = schedule_store.set_enabled
    calls: list[str] = []

    def fail_first(schedule_id, *args, **kwargs):
        calls.append(schedule_id)
        if len(calls) == 1:
            return False
        return switch(schedule_id, *args, **kwargs)

    schedule_store.set_enabled = fail_first
