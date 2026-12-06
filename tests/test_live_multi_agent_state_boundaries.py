"""
Live multi-agent state-boundary tests.

These tests exercise NATS routing, per-agent TaskManager ownership, durable
named-agent queues, and non-blocking AfterActionReport handling with
deterministic fake Strands model outputs. They intentionally avoid real LLM
providers so failures point at runtime boundaries rather than model behavior.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Iterator, Optional
from unittest.mock import MagicMock, patch

import pytest
from live_nats_client import nats_transport_config_from_env, resolve_live_transport_settings

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback for minimal live-test envs.
    load_dotenv = None

from assistant_gateway.runtime_config import load_runtime_config_file
from config_loader import load_config
from runtime_settings.projection import _project_transport
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_agents.strands_agent import UniversalAgent
from custom_agents.structured_llm_messages import (
    DelegateTaskAction,
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskQueryAction,
    TaskResponseAction,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import (
    AfterActionReport,
    Task,
    TaskQuery,
    TaskQueryChoiceOption,
)
from custom_messages.enums import (
    MessageMetaType,
    PlanActionType,
    PlanStatus,
    ProgressState,
    RequesterType,
    TaskHistoryImportance,
    TaskHistoryType,
)
from storage import resolve_storage_settings
from custom_transport.base import TransportPublishOptions
from custom_transport.nats_adapter import NatsTransportAdapter
from custom_transport.subjects import NatsSubjectMapper
from id_generation import new_id, new_id_suffix
from tests.broker_access_support import context_signer, forget_task_context_keys, use_scheduler_key


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.live,
    pytest.mark.nats,
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIVE_ENV_PATH = PROJECT_ROOT / "debug.env"
DEFAULT_LIVE_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
_LIVE_ENV_LOADED = False
_LIVE_CONFIG = None


class FakeAgentResult:
    def __init__(self, structured_output: StructuredAgentTurnDecision):
        self.structured_output = structured_output

    def __str__(self) -> str:
        return self.structured_output.model_dump_json()


class FakeStrandsAgent:
    def __init__(self, *responses: StructuredAgentTurnDecision):
        self._responses = list(responses)
        self.messages = []
        self.invocations: list[str] = []
        self.invoke_kwargs: list[dict] = []
        # Like a Strands agent: the turn makes its handler this agent's own for each call.
        self.callback_handler = None
        self.callback_handlers: list[object] = []

    async def invoke_async(self, prompt: str, **_: object) -> FakeAgentResult:
        self.invocations.append(prompt)
        self.invoke_kwargs.append(dict(_))
        self.callback_handlers.append(self.callback_handler)
        if not self._responses:
            raise AssertionError(
                "FakeStrandsAgent received more invocations than expected."
            )
        return FakeAgentResult(self._responses.pop(0))


class DelayedFakeStrandsAgent(FakeStrandsAgent):
    def __init__(self, delay_seconds: float, *responses: StructuredAgentTurnDecision):
        super().__init__(*responses)
        self.delay_seconds = delay_seconds

    async def invoke_async(self, prompt: str, **kwargs: object) -> FakeAgentResult:
        await asyncio.sleep(self.delay_seconds)
        return await super().invoke_async(prompt, **kwargs)


class ToolCallbackFakeStrandsAgent(FakeStrandsAgent):
    def __init__(self, tool_uses: list[dict], *responses: StructuredAgentTurnDecision):
        super().__init__(*responses)
        self.tool_uses = list(tool_uses)

    async def invoke_async(self, prompt: str, **kwargs: object) -> FakeAgentResult:
        callback_handler = self.callback_handler
        if callable(callback_handler):
            for tool_use in self.tool_uses:
                callback_handler(current_tool_use=tool_use)
        return await super().invoke_async(prompt, **kwargs)


class ActivatingPlanFakeStrandsAgent(FakeStrandsAgent):
    def __init__(
        self,
        activation_callback: Callable[[], dict],
        *responses: StructuredAgentTurnDecision,
    ):
        super().__init__(*responses)
        self._activation_callback = activation_callback
        self.activation_result: Optional[dict] = None

    async def invoke_async(self, prompt: str, **kwargs: object) -> FakeAgentResult:
        if self.activation_result is None:
            # Match Strands: synchronous tools execute on SDK worker threads.
            self.activation_result = await asyncio.to_thread(self._activation_callback)
        return await super().invoke_async(prompt, **kwargs)


def _load_live_env() -> None:
    global _LIVE_ENV_LOADED
    if _LIVE_ENV_LOADED:
        return
    env_path = Path(
        os.getenv("TEAM_NATS_LIVE_ENV", str(DEFAULT_LIVE_ENV_PATH))
    ).expanduser()
    if env_path.exists():
        if load_dotenv is not None:
            load_dotenv(env_path, override=True)
        else:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip().strip('"').strip("'")
    _LIVE_ENV_LOADED = True


# The person live after-action report tests work for.
LIVE_AAR_PERSON = "usr_live_aar"


@pytest.fixture
def signed_person(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], GatewayContext]]:
    """A person's gateway context for a team, signed as the gateway signs requests.

    This process trusts the test keys and holds the scheduler key, as the
    manager process does, so after-action reports are recorded for the person
    and their review runs signed for them
    (``custom_agents.after_action_report_identity``). The live environment is
    loaded first so its values cannot replace the test keys.
    """

    _load_live_env()
    use_scheduler_key(monkeypatch)

    def for_team(team_id: str) -> GatewayContext:
        return GatewayContext(
            canonical_user_id=LIVE_AAR_PERSON,
            task_context=context_signer().issue(team_id=team_id, person_id=LIVE_AAR_PERSON, person_roles=("member",)),
        )

    yield for_team
    forget_task_context_keys()


def _live_config():
    global _LIVE_CONFIG
    if _LIVE_CONFIG is not None:
        return _LIVE_CONFIG
    _load_live_env()
    config_path = Path(
        os.getenv("TEAM_NATS_LIVE_CONFIG", str(DEFAULT_LIVE_CONFIG_PATH))
    ).expanduser()
    if config_path.exists():
        _LIVE_CONFIG = load_runtime_config_file(config_path)
    else:
        _LIVE_CONFIG = load_config(None, search_default_paths=False)
    return _LIVE_CONFIG


def _task_response(
    answer: str, *, aar: Optional[AfterActionReport] = None
) -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.RESPONSE,
                    answer=answer,
                ),
                after_action_report=aar,
            )
        ],
    )


def _task_request(
    problem_statement: str,
    *,
    target_named_agent_type: str,
    target_agent_name: str | None = None,
) -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement=problem_statement,
                ),
                target_named_agent_type=target_named_agent_type,
                target_agent_name=target_agent_name,
            )
        ],
    )


def _task_query_request(
    message: str,
    *,
    choice_mode: str,
    choices: list[TaskQueryChoiceOption],
    allow_free_text: bool = True,
) -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            TaskQueryAction(
                task_query=TaskQuery(
                    query_type=MessageMetaType.REQUEST,
                    message=message,
                    choice_mode=choice_mode,
                    choices=choices,
                    allow_free_text=allow_free_text,
                )
            )
        ]
    )


def _manager_escalation_request(
    problem_statement: str,
    *,
    escalation: ManagerEscalationContext,
) -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement=problem_statement,
                ),
                target_named_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
                requester_type=RequesterType.AGENT_REQUESTER,
                manager_escalation=escalation,
            )
        ],
    )


def _unroutable_task_request(problem_statement: str) -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            DelegateTaskAction(
                task=StructuredTaskPayload(
                    task_type=MessageMetaType.REQUEST,
                    problem_statement=problem_statement,
                ),
                requester_type=RequesterType.AGENT_REQUESTER,
            )
        ],
    )


def _find_callback_instances(callback: object, cls: type) -> list[object]:
    found: list[object] = []
    seen: set[int] = set()

    def visit(value: object) -> None:
        value_id = id(value)
        if value_id in seen:
            return
        seen.add(value_id)
        if isinstance(value, cls):
            found.append(value)
            return
        if isinstance(value, (str, bytes, bytearray, int, float, bool, type(None))):
            return
        if isinstance(value, dict):
            for child in value.values():
                visit(child)
            return
        if isinstance(value, (list, tuple, set)):
            for child in value:
                visit(child)
            return
        try:
            children = vars(value).values()
        except TypeError:
            return
        for child in children:
            visit(child)

    visit(callback)
    return found


def _agent(
    *,
    agent_id: str,
    name: str,
    team_id: str,
    named_agent_type: str,
    db_path: Path,
    workspace_dir: Path,
    is_lead: bool = False,
    debug: Optional[dict] = None,
    max_tool_calls_per_task: Optional[int] = None,
) -> UniversalAgent:
    storage_settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}}
    )
    agent_kwargs = {
        "id": agent_id,
        "name": name,
        "named_agent_type": named_agent_type,
        "team_id": team_id,
        # Tests install the exact routing map explicitly below. Constructing
        # as a lead imports the full role registry and can trip unrelated tool
        # schema failures before the NATS boundary under test is reached. Tests
        # that need team-lead broker setup set `agent.is_team_lead` after
        # construction via the is_lead flag below.
        "is_team_lead": False,
        **_project_transport(transport_cfg=resolve_live_transport_settings().model_dump()),
        "task_manager": TaskManager(
            db_path=str(db_path),
            logger=logging.getLogger(f"TaskManager.{agent_id}"),
            storage_settings=storage_settings,
        ),
        "workspace_dir": str(workspace_dir),
        # Embedded agent: its working folder is its own instance root. Set it
        # explicitly so a TEAM_INSTANCE_ROOT left by an earlier test in this
        # process cannot move its runtime records.
        "instance_root": str(workspace_dir),
        "memory_graph_enabled": False,
        "activity_collector_base_url": None,
        "subtask_watchdog_interval_seconds": 3600,
        "model_provider": "openai",
        "model_id": "fake-live-test-model",
    }
    if debug is not None:
        agent_kwargs["debug"] = debug
    if max_tool_calls_per_task is not None:
        agent_kwargs["max_tool_calls_per_task"] = max_tool_calls_per_task

    agent = UniversalAgent(
        **agent_kwargs,
    )
    if is_lead:
        agent.is_team_lead = True
        # Construction reads the flag to turn on parallel lanes (custom_agents.execution_lanes).
        agent.task_manager.parallel_lanes_enabled = True
    return agent


_LIVE_NAMED_TYPES = (
    "TeamArchitect",
    "CodeWritingAgent",
    "WebResearchAgent",
    "PersonalAdminAgent",
    "ResearchComparisonAgent",
    "HomeErrandsAgent",
    "LearningCoachingAgent",
    "InternalImprovementAgent",
    "MemReviewAgent",
)


class LiveNatsQueue:
    def __init__(self, name: str) -> None:
        self.name = name
        self._messages: asyncio.Queue[MessageEnvelope] = asyncio.Queue()

    async def push(self, envelope: MessageEnvelope) -> None:
        await self._messages.put(envelope)

    async def get(
        self, timeout: float = 1.0, fail: bool = False
    ) -> MessageEnvelope | None:
        try:
            return await asyncio.wait_for(self._messages.get(), timeout=timeout)
        except asyncio.TimeoutError:
            if fail:
                raise
            return None


class LiveNatsChannel:
    def __init__(self, *, team_id: str) -> None:
        self.team_id = team_id
        config = nats_transport_config_from_env(name=f"live-boundary-{new_id_suffix()}")
        self.mapper = NatsSubjectMapper(
            team_id=team_id,
            subject_prefix=config.subject_prefix,
            named_agent_type_queue_map={
                named_type: f"{team_id}_{named_type}"
                for named_type in _LIVE_NAMED_TYPES
            },
        )
        self.adapter = NatsTransportAdapter(
            config=config,
            mapper=self.mapper,
            logger=logging.getLogger("LiveNatsChannel"),
        )
        self._connected = False

    async def connect(self) -> None:
        if not self._connected:
            await self.adapter.connect(reconcile_topology=True)
            self._connected = True

    async def close(self) -> None:
        await self.adapter.close()
        self._connected = False

    async def declare_queue(
        self,
        name: str,
        *,
        durable: bool = False,
        auto_delete: bool = False,
    ) -> LiveNatsQueue:
        await self.connect()
        queue = LiveNatsQueue(name)
        should_subscribe = (
            durable
            or auto_delete
            or "gateway" in name
            or name.endswith("_user_interact_queue")
        )
        if should_subscribe:

            async def handler(delivery) -> None:
                await queue.push(delivery.envelope)
                await delivery.ack()

            await self.adapter.subscribe_route(
                name=f"live-boundary:{name}",
                routing_key=name,
                handler=handler,
                durable_name=self.mapper.durable_name(new_id("live_boundary")),
            )
        return queue

    async def publish(self, routing_key: str, envelope: MessageEnvelope) -> None:
        await self.connect()
        await self.adapter.publish(
            envelope=envelope,
            routing_key=routing_key,
            options=TransportPublishOptions(durable=True),
        )


class LiveNatsConnection:
    def __init__(self, *, team_id: str) -> None:
        self._channel = LiveNatsChannel(team_id=team_id)

    async def channel(self) -> LiveNatsChannel:
        await self._channel.connect()
        return self._channel

    async def close(self) -> None:
        await self._channel.close()


async def _connect_nats(team_id: str) -> LiveNatsConnection:
    return LiveNatsConnection(team_id=team_id)


async def _start_agent(agent: UniversalAgent) -> asyncio.Task:
    task = asyncio.create_task(agent.connect())
    await asyncio.sleep(1.2)
    return task


async def _stop_agents(agent_tasks: list[tuple[UniversalAgent, asyncio.Task]]) -> None:
    for agent, _ in agent_tasks:
        with contextlib.suppress(Exception):
            await agent.exit_agent()
    for _, task in agent_tasks:
        if task.done():
            continue
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=6)
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def _publish_envelope(
    channel: LiveNatsChannel, routing_key: str, envelope: MessageEnvelope
) -> None:
    await channel.publish(routing_key, envelope)


async def _wait_for(
    predicate: Callable[[], bool],
    *,
    timeout: float = 12.0,
    interval: float = 0.1,
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("Timed out waiting for live runtime condition.")


async def _wait_for_response(
    queue: LiveNatsQueue, *, timeout: float = 20.0
) -> MessageEnvelope:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        message = await queue.get(timeout=1, fail=False)
        if message is not None:
            return message
        await asyncio.sleep(0.1)
    raise AssertionError(f"Timed out waiting for response on queue {queue.name}.")


def _archive_row(
    task_manager: TaskManager, task_id: str, owner_agent_id: str
) -> Optional[dict]:
    archived = task_manager.get_task_from_db(
        task_id,
        owner_agent_id=owner_agent_id,
    )
    if archived is None:
        return None
    archived["task"] = archived["main_task"]
    return archived


async def test_live_worker_manager_escalation_round_trips_through_team_architect(monkeypatch) -> (
    None
):
    team_id = new_id("team_mgr_esc")
    manager_id = new_id("manager")
    worker_id = new_id("internal")
    worker_task_id = new_id("worker_schedule")
    manager_route = f"{team_id}_{TEAM_ARCHITECT_AGENT_TYPE}"
    worker_route = f"{team_id}_InternalImprovementAgent"
    user_route = new_id("usr_mgr_esc")
    # Stand in for this team's configured gateway route. The worker's reply
    # route is deliberately different, so a question sent there cannot pass.
    monkeypatch.setattr("custom_agents.message_routing.person_chat_route", lambda *args, **kwargs: user_route)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "manager-escalation.db"
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()

        escalation = ManagerEscalationContext(
            escalation_type="needs_user_input",
            source_task_id=worker_task_id,
            source_schedule_id="schedule_model_capability_probe",
            source_agent_id=worker_id,
            source_agent_name="internal",
            source_named_agent_type="InternalImprovementAgent",
            original_requester="worker_schedule",
            choice_mode="single",
            choices=[
                TaskQueryChoiceOption(
                    option_id="approve_image_true",
                    label="Approve supports_image_input=true",
                    recommended=True,
                )
            ],
            proposed_config_changes=[
                {
                    "path": "llm.overrides.fireworks/deepseek-v4-flash.supports_image_input",
                    "value": True,
                }
            ],
        )
        manager_llm = FakeStrandsAgent(
            _task_query_request(
                "Approve the capability update?", choice_mode="single", choices=escalation.choices,
            ),
            _task_response("MANAGER_GUIDANCE: user approved the capability update.")
        )
        worker_llm = FakeStrandsAgent(
            _manager_escalation_request(
                "ESCALATION_NEEDS_USER_APPROVAL: ask the user to approve the capability update.",
                escalation=escalation,
            ),
            _task_response(
                "WORKER_FINAL: applied manager-approved capability decision."
            ),
        )

        with (
            patch(
                "custom_agents.strands_agent.Agent",
                side_effect=[manager_llm, worker_llm],
            ),
            patch(
                "custom_agents.strands_agent.UniversalAgent._configure_model",
                return_value=MagicMock(),
            ),
        ):
            manager = _agent(
                agent_id=manager_id,
                name="manager",
                team_id=team_id,
                named_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
                db_path=db_path,
                workspace_dir=workspace_dir,
                is_lead=True,
            )
            manager.named_agent_type_queue_map.update(
                {"InternalImprovementAgent": worker_route}
            )
            worker = _agent(
                agent_id=worker_id,
                name="internal",
                team_id=team_id,
                named_agent_type="InternalImprovementAgent",
                db_path=db_path,
                workspace_dir=workspace_dir,
            )
            worker.named_agent_type_queue_map.update(
                {TEAM_ARCHITECT_AGENT_TYPE: manager_route}
            )
            manager_received_envelopes: list[MessageEnvelope] = []
            original_manager_delivery = manager.on_nats_delivery

            async def recording_manager_delivery(delivery) -> None:
                manager_received_envelopes.append(delivery.envelope)
                await original_manager_delivery(delivery)

            object.__setattr__(manager, "on_nats_delivery", recording_manager_delivery)

            agent_tasks: list[tuple[UniversalAgent, asyncio.Task]] = []
            connection = await _connect_nats(team_id)
            try:
                channel = await connection.channel()
                user_queue = await channel.declare_queue(
                    user_route,
                    durable=False,
                    auto_delete=True,
                )

                for agent in (manager, worker):
                    agent_tasks.append((agent, await _start_agent(agent)))

                worker_task = Task(
                    task_id=worker_task_id,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Scheduled worker task: inspect unknown model capabilities.",
                )
                await _publish_envelope(
                    channel,
                    worker_route,
                    MessageEnvelope(
                        msg_content=worker_task,
                        msg_header=MessageHeader(
                            from_agent_id="live-test-scheduler",
                            to_routing_path=worker_route,
                            response_routing_key=user_queue.name,
                        ),
                        msg_meta=MessageMeta(
                            from_agent_name="live-test-scheduler",
                            requester_type=RequesterType.TIMER_REQUESTER,
                            is_response_requested=True,
                            msg_correlation_id=f"corr_{worker_task_id}",
                            conversation_id=f"conversation_{worker_task_id}",
                            request_timezone="America/Chicago",
                        ),
                    ),
                )

                await _wait_for(
                    lambda: any(
                        isinstance(envelope.msg_content, Task)
                        and envelope.msg_content.problem_statement
                        == "ESCALATION_NEEDS_USER_APPROVAL: ask the user to approve the capability update."
                        for envelope in manager_received_envelopes
                    ),
                    timeout=20,
                )
                escalation_envelope = next(
                    envelope
                    for envelope in manager_received_envelopes
                    if isinstance(envelope.msg_content, Task)
                    and envelope.msg_content.problem_statement
                    == "ESCALATION_NEEDS_USER_APPROVAL: ask the user to approve the capability update."
                )
                assert isinstance(escalation_envelope.msg_content, Task)
                assert escalation_envelope.msg_content.problem_statement == (
                    "ESCALATION_NEEDS_USER_APPROVAL: ask the user to approve the capability update."
                )
                assert escalation_envelope.msg_meta.manager_escalation is not None
                assert (
                    escalation_envelope.msg_meta.manager_escalation.escalation_type
                    == "needs_user_input"
                )
                assert (
                    escalation_envelope.msg_meta.manager_escalation.original_requester
                    == "worker_schedule"
                )
                assert (
                    escalation_envelope.msg_meta.manager_escalation.choices[0].option_id
                    == "approve_image_true"
                )

                question = await _wait_for_response(user_queue, timeout=20)
                assert isinstance(question.msg_content, TaskQuery)
                assert question.msg_content.message == "Approve the capability update?"
                assert question.msg_content.choices == escalation.choices
                for detail in ("needs_user_input", "approve_image_true", "supports_image_input"):
                    assert detail in manager_llm.invocations[0]
                await _publish_envelope(
                    channel, manager.id,
                    MessageEnvelope(
                        msg_content=TaskQuery(
                            task_query_id=question.msg_content.task_query_id,
                            parent_task_id=question.msg_content.parent_task_id,
                            query_type=MessageMetaType.RESPONSE, message="Approved.",
                            selected_choice_ids=["approve_image_true"],
                        ),
                        msg_header=MessageHeader(from_agent_id="live-test-user", to_routing_path=manager.id, response_routing_key=user_queue.name),
                        msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER, msg_correlation_id=question.msg_meta.msg_correlation_id, conversation_id=question.msg_meta.conversation_id),
                    ),
                )
                final_envelope = await _wait_for_response(user_queue, timeout=30)

                assert isinstance(final_envelope.msg_content, Task)
                assert final_envelope.msg_content.task_id == worker_task_id
                assert final_envelope.msg_content.task_type == MessageMetaType.RESPONSE
                assert (
                    final_envelope.msg_content.answer
                    == "WORKER_FINAL: applied manager-approved capability decision."
                )

                await _wait_for(
                    lambda: (
                        len(manager_llm.invocations) == 2
                        and len(worker_llm.invocations) == 2
                        and _archive_row(worker.task_manager, worker_task_id, worker_id)
                        is not None
                        # Guidance can reach the worker before the manager
                        # commits its own completed escalation task.
                        and _archive_row(
                            manager.task_manager,
                            escalation_envelope.msg_content.task_id,
                            manager_id,
                        ) is not None
                    ),
                    timeout=20,
                )
                escalation_archive = _archive_row(
                    manager.task_manager,
                    escalation_envelope.msg_content.task_id,
                    manager_id,
                )
                assert escalation_archive is not None
                assert escalation_archive["task"].problem_statement == (
                    "ESCALATION_NEEDS_USER_APPROVAL: ask the user to approve the capability update."
                )
                assert (
                    escalation_archive["task"].answer
                    == "MANAGER_GUIDANCE: user approved the capability update."
                )
                assert escalation_archive["task"].task_id != worker_task_id
            finally:
                await _stop_agents(agent_tasks)
                await connection.close()


class WorkingThenEscalatingFakeStrandsAgent(FakeStrandsAgent):
    """A worker model whose first turn edits a page (a tool call) before it escalates."""

    async def invoke_async(self, prompt: str, **kwargs: object) -> FakeAgentResult:
        if not self.invocations:
            self.messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "toolUse": {
                                    "toolUseId": "edit_1",
                                    "name": "knowledge_write",
                                    "input": {"path": "team/home.md", "change": "link five personal pages"},
                                }
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [{"toolResult": {"toolUseId": "edit_1", "status": "success", "content": [{"text": "saved"}]}}],
                    },
                ]
            )
        return await super().invoke_async(prompt, **kwargs)


def _register_manager_delegation(
    manager: UniversalAgent,
    *,
    parent_task_id: str,
    subtask_id: str,
    specialist_type: str,
    problem_statement: str,
    user_queue_name: str,
    gateway_context: Optional[GatewayContext] = None,
) -> MessageEnvelope:
    """Register a parent task and its delegated subtask; both carry ``gateway_context`` when given."""

    now = "2026-04-25T00:00:00+00:00"
    parent = Task(
        task_id=parent_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Coordinate two specialists and synthesize the result.",
    )
    parent_header = MessageHeader(
        from_agent_id="live-test-user",
        to_routing_path=manager.id,
        response_routing_key=user_queue_name,
    )
    parent_meta = MessageMeta(
        from_agent_name="live-test-user",
        requester_type=RequesterType.USER_REQUESTER,
        is_response_requested=True,
        msg_correlation_id=f"corr_{parent_task_id}",
        conversation_id=f"conversation_{parent_task_id}",
        request_timezone="America/Chicago",
        gateway_context=gateway_context,
    )
    if manager.task_manager.get_task_info(parent_task_id) is None:
        assert manager.task_manager.add_task(parent, parent_header, parent_meta, owner_person_id=None)

    subtask = Task(
        task_id=subtask_id,
        parent_task_id=parent_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=problem_statement,
    )
    subtask_header = MessageHeader(
        from_agent_id=manager.id,
        to_routing_path=f"{manager.team_id}_{specialist_type}",
        response_routing_key=manager.id,
    )
    subtask_meta = MessageMeta(
        from_agent_name=manager.name,
        to_named_agent_type=specialist_type,
        requester_type=RequesterType.AGENT_REQUESTER,
        is_response_requested=True,
        msg_correlation_id=f"corr_{parent_task_id}",
        conversation_id=f"conversation_{parent_task_id}",
        request_timezone="America/Chicago",
        # A delegated task carries its parent request's context unchanged.
        gateway_context=gateway_context.model_copy(deep=True) if gateway_context is not None else None,
    )
    assert manager.task_manager.add_subtask(
        parent_task_id, subtask, subtask_header, subtask_meta
    )
    action = manager.task_manager.record_plan_action(
        parent_task_id,
        PlanActionType.CHECKPOINT,
        f"Delegated {subtask_id} to {specialist_type}.",
        related_task_id=subtask_id,
        details={"specialist_type": specialist_type},
        agent_name=manager.name,
        agent_id=manager.id,
    )
    assert action is not None
    manager.task_manager.update_main_task_state(
        parent_task_id, ProgressState.WAITING, now
    )
    outbound_subtask = manager._task_request_transport_copy(subtask)
    assert "plan_id" not in outbound_subtask.model_dump()
    assert outbound_subtask.execution_history == []
    return MessageEnvelope(
        msg_content=outbound_subtask, msg_header=subtask_header, msg_meta=subtask_meta
    )


@pytest.mark.parametrize("lose_claim", [False, True])
async def test_live_manager_two_specialists_keep_state_separate_and_record_aar(
    signed_person: Callable[[str], GatewayContext],
    monkeypatch,
    lose_claim,
) -> None:
    if lose_claim:
        from custom_tools.comms_tools import TeamComms
        from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1

        publish = TeamComms.send_message

        async def publish_without_claim(self, message, *args, **kwargs):
            if isinstance(message.msg_content, DelegatedTaskClaimedV1):
                raise TimeoutError("Admission claim could not be published.")
            return await publish(self, message, *args, **kwargs)

        monkeypatch.setattr(TeamComms, "send_message", publish_without_claim)
    team_id = new_id("team_live_state")
    parent_task_id = new_id("parent")
    research_task_id = new_id("research")
    code_task_id = new_id("code")
    manager_id = new_id("manager")
    web_id = new_id("web")
    code_id = new_id("code_agent")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "state-boundaries.db"
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()

        aar = AfterActionReport(
            report_id=new_id("aar"),
            summary="Research identified a reusable source-ranking constraint.",
            durable_context_candidates=[
                "Prefer official model/provider docs before benchmark roundups."
            ],
            risks_or_followups=["Benchmark pages can lag current model releases."],
            evidence_refs=[research_task_id],
            recommended_importance=TaskHistoryImportance.HIGH,
        )
        manager_llm = FakeStrandsAgent(
            _task_response("Final synthesis from both specialists.")
        )
        web_llm = FakeStrandsAgent(_task_response("Research complete.", aar=aar))
        code_llm = FakeStrandsAgent(_task_response("Implementation review complete."))

        with (
            patch(
                "custom_agents.strands_agent.Agent",
                side_effect=[manager_llm, web_llm, code_llm],
            ),
            patch(
                "custom_agents.strands_agent.UniversalAgent._configure_model",
                return_value=MagicMock(),
            ),
        ):
            manager = _agent(
                agent_id=manager_id,
                name="manager",
                team_id=team_id,
                named_agent_type="TeamArchitect",
                db_path=db_path,
                workspace_dir=workspace_dir,
                is_lead=True,
            )
            manager.named_agent_type_queue_map.update(
                {
                    "WebResearchAgent": f"{team_id}_WebResearchAgent",
                    "CodeWritingAgent": f"{team_id}_CodeWritingAgent",
                }
            )
            web = _agent(
                agent_id=web_id,
                name="web",
                team_id=team_id,
                named_agent_type="WebResearchAgent",
                db_path=db_path,
                workspace_dir=workspace_dir,
            )
            code = _agent(
                agent_id=code_id,
                name="code",
                team_id=team_id,
                named_agent_type="CodeWritingAgent",
                db_path=db_path,
                workspace_dir=workspace_dir,
            )

            agent_tasks: list[tuple[UniversalAgent, asyncio.Task]] = []
            connection = await _connect_nats(team_id)
            try:
                channel = await connection.channel()
                user_queue = await channel.declare_queue(
                    new_id("live_user"),
                    durable=False,
                    auto_delete=True,
                )

                for agent in (manager, web, code):
                    agent_tasks.append((agent, await _start_agent(agent)))

                person_context = signed_person(team_id)
                research_env = _register_manager_delegation(
                    manager,
                    parent_task_id=parent_task_id,
                    subtask_id=research_task_id,
                    specialist_type="WebResearchAgent",
                    problem_statement="Research current model context.",
                    user_queue_name=user_queue.name,
                    gateway_context=person_context,
                )
                code_env = _register_manager_delegation(
                    manager,
                    parent_task_id=parent_task_id,
                    subtask_id=code_task_id,
                    specialist_type="CodeWritingAgent",
                    problem_statement="Check implementation implications.",
                    user_queue_name=user_queue.name,
                    gateway_context=person_context,
                )

                await _publish_envelope(
                    channel, f"{team_id}_WebResearchAgent", research_env
                )
                await _publish_envelope(
                    channel, f"{team_id}_CodeWritingAgent", code_env
                )

                final_envelope = await _wait_for_response(user_queue)
                assert isinstance(final_envelope.msg_content, Task)
                assert final_envelope.msg_content.task_id == parent_task_id
                assert final_envelope.msg_content.task_type == MessageMetaType.RESPONSE
                assert (
                    final_envelope.msg_content.answer
                    == "Final synthesis from both specialists."
                )

                await _wait_for(
                    lambda: (
                        _archive_row(manager.task_manager, parent_task_id, manager_id)
                        is not None
                        and len(
                            manager.task_manager.list_after_action_report_reviews(
                                person_id=LIVE_AAR_PERSON
                            )
                        )
                        == 1
                    )
                )

                manager_parent = _archive_row(
                    manager.task_manager, parent_task_id, manager_id
                )
                web_archive = _archive_row(web.task_manager, research_task_id, web_id)
                code_archive = _archive_row(code.task_manager, code_task_id, code_id)

                assert manager_parent is not None
                assert web_archive is not None
                assert code_archive is not None
                manager_plan_id = manager.task_manager.get_task_plan_id(parent_task_id)
                assert manager_plan_id
                assert "plan_id" not in manager_parent["task"].model_dump()
                manager_plan = manager.task_manager.get_plan(manager_plan_id)
                assert manager_plan is not None
                assert manager_plan.status == PlanStatus.COMPLETED
                assert {parent_task_id, research_task_id, code_task_id}.issubset(
                    set(manager_plan.related_task_ids)
                )
                assert {
                    action.related_task_id
                    for action in manager_plan.plan_actions
                    if action.action_type == PlanActionType.CHECKPOINT
                }.issuperset({research_task_id, code_task_id})
                assert "plan_id" not in web_archive["task"].model_dump()
                assert "plan_id" not in code_archive["task"].model_dump()
                assert web.task_manager.get_task_plan_id(research_task_id) is None
                assert code.task_manager.get_task_plan_id(code_task_id) is None
                web_plan = web.task_manager.get_plan(manager_plan_id)
                code_plan = code.task_manager.get_plan(manager_plan_id)
                assert web_plan is None
                assert code_plan is None
                assert (
                    _archive_row(manager.task_manager, research_task_id, manager_id)
                    is None
                )
                assert (
                    _archive_row(manager.task_manager, code_task_id, manager_id) is None
                )
                assert _archive_row(web.task_manager, code_task_id, web_id) is None
                assert (
                    _archive_row(code.task_manager, research_task_id, code_id) is None
                )

                aar_entries = [
                    entry
                    for entry in manager_parent["task"].execution_history
                    if entry.entry_type == TaskHistoryType.AGENT_NOTE
                    and (entry.details or {}).get("report_id") == aar.report_id
                ]
                pending_aar_reviews = (
                    manager.task_manager.list_after_action_report_reviews(
                        person_id=LIVE_AAR_PERSON
                    )
                )
                assert len(pending_aar_reviews) == 1
                # The report was recorded for the person the parent request works for.
                assert pending_aar_reviews[0].person_id == LIVE_AAR_PERSON
                assert pending_aar_reviews[0].identity_verified
                assert pending_aar_reviews[0].report_id == aar.report_id
                assert pending_aar_reviews[0].source_task_id == research_task_id
                assert (
                    pending_aar_reviews[0].source_named_agent_type == "WebResearchAgent"
                )
                assert pending_aar_reviews[0].batch_id
                # Review admission and schedule installation are separate awaited
                # commits. Wait for the durable schedule, not just its review row.
                await _wait_for(
                    lambda: any(
                        row["schedule_name"]
                        == f"after_action_report_batch_review:{pending_aar_reviews[0].batch_id}"
                        for row in manager._schedule_store.get_all()
                    )
                )
                schedules = manager._schedule_store.get_all()
                assert any(
                    row["schedule_name"]
                    == f"after_action_report_batch_review:{pending_aar_reviews[0].batch_id}"
                    for row in schedules
                )
                if aar_entries:
                    assert len(aar_entries) == 1
                    assert aar_entries[0].details["source_task_id"] == research_task_id
                    assert (
                        aar_entries[0].details["source_named_agent_type"]
                        == "WebResearchAgent"
                    )
                    assert (
                        aar_entries[0].details["review_state"]
                        == "pending_manager_review"
                    )
                else:
                    assert pending_aar_reviews[0].batch_id
            finally:
                await _stop_agents(agent_tasks)
                await connection.close()


async def test_live_named_queue_task_survives_specialist_restart_gap_and_completes() -> (
    None
):
    team_id = new_id("team_restart")
    direct_task_id = new_id("restart_task")
    manager_id = new_id("manager")
    web_id = new_id("web")
    first_code_id = new_id("code_old")
    replacement_code_id = new_id("code_new")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "restart-gap.db"
        workspace_dir = tmp_path / "workspace"
        workspace_dir.mkdir()

        idle_manager_llm = FakeStrandsAgent()
        idle_web_llm = FakeStrandsAgent()
        idle_first_code_llm = FakeStrandsAgent()
        replacement_code_llm = FakeStrandsAgent(
            _task_response("Replacement specialist completed queued work.")
        )

        with (
            patch(
                "custom_agents.strands_agent.Agent",
                side_effect=[
                    idle_manager_llm,
                    idle_web_llm,
                    idle_first_code_llm,
                    replacement_code_llm,
                ],
            ),
            patch(
                "custom_agents.strands_agent.UniversalAgent._configure_model",
                return_value=MagicMock(),
            ),
        ):
            manager = _agent(
                agent_id=manager_id,
                name="manager",
                team_id=team_id,
                named_agent_type="TeamArchitect",
                db_path=db_path,
                workspace_dir=workspace_dir,
                is_lead=True,
            )
            manager.named_agent_type_queue_map.update(
                {
                    "WebResearchAgent": f"{team_id}_WebResearchAgent",
                    "CodeWritingAgent": f"{team_id}_CodeWritingAgent",
                }
            )
            web = _agent(
                agent_id=web_id,
                name="web",
                team_id=team_id,
                named_agent_type="WebResearchAgent",
                db_path=db_path,
                workspace_dir=workspace_dir,
            )
            first_code = _agent(
                agent_id=first_code_id,
                name="code-old",
                team_id=team_id,
                named_agent_type="CodeWritingAgent",
                db_path=db_path,
                workspace_dir=workspace_dir,
            )

            agent_tasks: list[tuple[UniversalAgent, asyncio.Task]] = []
            connection = await _connect_nats(team_id)
            try:
                channel = await connection.channel()
                user_queue = await channel.declare_queue(
                    new_id("usr_restart"),
                    durable=False,
                    auto_delete=True,
                )

                for agent in (manager, web, first_code):
                    agent_tasks.append((agent, await _start_agent(agent)))

                await _stop_agents([(first_code, agent_tasks.pop()[1])])

                task = Task(
                    task_id=direct_task_id,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Complete this task after a same-role restart gap.",
                )
                envelope = MessageEnvelope(
                    msg_content=task,
                    msg_header=MessageHeader(
                        from_agent_id="live-test-user",
                        to_routing_path=f"{team_id}_CodeWritingAgent",
                        response_routing_key=user_queue.name,
                    ),
                    msg_meta=MessageMeta(
                        from_agent_name="live-test-user",
                        to_named_agent_type="CodeWritingAgent",
                        requester_type=RequesterType.USER_REQUESTER,
                        is_response_requested=True,
                        msg_correlation_id=f"corr_{direct_task_id}",
                        conversation_id=f"conversation_{direct_task_id}",
                        request_timezone="America/Chicago",
                    ),
                )
                await _publish_envelope(
                    channel, f"{team_id}_CodeWritingAgent", envelope
                )

                replacement_code = _agent(
                    agent_id=replacement_code_id,
                    name="code-new",
                    team_id=team_id,
                    named_agent_type="CodeWritingAgent",
                    db_path=db_path,
                    workspace_dir=workspace_dir,
                )
                agent_tasks.append(
                    (replacement_code, await _start_agent(replacement_code))
                )

                response = await _wait_for_response(user_queue)
                assert isinstance(response.msg_content, Task)
                assert response.msg_content.task_id == direct_task_id
                assert response.msg_content.task_type == MessageMetaType.RESPONSE
                assert (
                    response.msg_content.answer
                    == "Replacement specialist completed queued work."
                )

                await _wait_for(
                    lambda: (
                        _archive_row(
                            replacement_code.task_manager,
                            direct_task_id,
                            replacement_code_id,
                        )
                        is not None
                    )
                )
                assert (
                    _archive_row(first_code.task_manager, direct_task_id, first_code_id)
                    is None
                )
                replacement_archive = _archive_row(
                    replacement_code.task_manager,
                    direct_task_id,
                    replacement_code_id,
                )
                assert replacement_archive is not None
                assert (
                    replacement_archive["task"].answer
                    == "Replacement specialist completed queued work."
                )
            finally:
                await _stop_agents(agent_tasks)
                await connection.close()
