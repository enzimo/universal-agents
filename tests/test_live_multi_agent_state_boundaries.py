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
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Optional
from unittest.mock import MagicMock, patch

import pytest
from live_nats_client import (
    nats_transport_config_from_env,
    resolve_live_transport_settings,
)

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback for minimal live-test envs.
    load_dotenv = None

from config_loader import load_config
from custom_agents import delegation_runtime
from custom_agents.delegated_work_runtime import record_publication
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
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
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
from custom_transport.nats_adapter import NatsTransportAdapter
from id_generation import new_id, new_id_suffix
from runtime_settings.projection import _project_transport
from config_loader import load_runtime_config_file
from storage import resolve_storage_settings
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_scheduler_key,
)
from tests.test_live_team_services import broker  # noqa: F401 - isolated NATS fixture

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

    async def invoke_async(self, prompt: object, **_: object) -> FakeAgentResult:
        prompt_text = (
            prompt
            if isinstance(prompt, str)
            else "\n".join(str(block.get("text", "")) for block in prompt if isinstance(block, dict))
            if isinstance(prompt, list)
            else str(prompt)
        )
        self.invocations.append(prompt_text)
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
            task_context=signed_task_token(LIVE_AAR_PERSON, team_id=team_id, roles=("member",)),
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
        # Construction reads the flag to turn on parallel lanes (runtime_hosting.execution_lanes).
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


_ACTIVE_P1_CHANNELS: dict[str, "LiveNatsChannel"] = {}


def _decode_p1_reply_frame(frame: dict, blob_store: object | None = None) -> MessageEnvelope | None:
    """Decode a signed protocol 1 reply frame (``task.result``, ``task.question``, ``person.notify``) into a ``MessageEnvelope``."""
    from custom_messages.contracts.task_v1 import TaskQuery, TaskQueryChoiceOption

    kind = str(frame.get("kind") or "")
    body = frame.get("body") or {}
    issuer = frame.get("issuer") or {}
    sender_id = str(issuer.get("agent") or issuer.get("runtime") or "agent")
    ts = str(frame.get("issued_at") or datetime.now(timezone.utc).isoformat())

    if kind == "task.result":
        task_id = str(body.get("task_id") or "")
        outcome = body.get("outcome") or {}
        status = str(outcome.get("state") or outcome.get("status") or "completed")
        answer_text: str | None = None
        errors: list[str] = []
        ans_obj = outcome.get("answer")
        if isinstance(ans_obj, dict):
            if ans_obj.get("form") in {"text", "inline"}:
                answer_text = str(ans_obj.get("text") or "")
            elif ans_obj.get("form") == "file" and blob_store is not None:
                ref = ans_obj.get("text_file") or ans_obj.get("blob") or {}
                sha = str(ref.get("sha256") or "")
                get_sync = getattr(blob_store, "_blobs", None)
                if isinstance(get_sync, dict) and sha in get_sync:
                    answer_text = get_sync[sha].decode("utf-8", errors="replace")
        if status == "failed":
            failure_obj = outcome.get("failure") if isinstance(outcome.get("failure"), dict) else {}
            detail = str(
                failure_obj.get("message")
                or failure_obj.get("category")
                or outcome.get("detail")
                or outcome.get("category")
                or "failed"
            )
            errors.append(detail)
            if answer_text is None:
                answer_text = detail
            state = ProgressState.FAILED
        elif status == "cancelled":
            reason = str(outcome.get("reason") or "cancelled")
            errors.append(reason)
            state = ProgressState.CANCELLED
        elif status == "paused":
            state = ProgressState.WAITING
        else:
            missing = outcome.get("missing")
            if isinstance(missing, str) and missing:
                errors.append(missing)
            state = ProgressState.COMPLETED
        task = Task(
            task_id=task_id,
            task_type=MessageMetaType.RESPONSE,
            answer=answer_text,
            errors=errors,
            task_state=[(state, ts)],
        )
        return MessageEnvelope(
            msg_content=task,
            msg_header=MessageHeader(from_agent_id=sender_id, to_routing_path="reply"),
            msg_meta=MessageMeta(
                from_agent_name=sender_id,
                conversation_id=body.get("conversation_id"),
            ),
        )

    if kind == "task.question":
        q_obj = body.get("question")
        q_text = str(body.get("text") or (q_obj.get("text") if isinstance(q_obj, dict) else "") or "")
        purpose = body.get("purpose") or {}
        choices = [
            TaskQueryChoiceOption(
                option_id=str(c.get("id") or c.get("choice_id") or ""),
                label=str(c.get("label") or ""),
                description=c.get("description"),
                recommended=bool(c.get("recommended", False)),
            )
            for c in (purpose.get("choices") or [])
            if isinstance(c, dict)
        ]
        query = TaskQuery(
            task_query_id=str(body.get("question_id") or ""),
            parent_task_id=str(body.get("task_id") or ""),
            query_type=MessageMetaType.REQUEST,
            message=q_text,
            choice_mode=purpose.get("choice_mode"),
            choices=choices,
            allow_free_text=bool(purpose.get("allow_free_text", True)),
        )
        return MessageEnvelope(
            msg_content=query,
            msg_header=MessageHeader(from_agent_id=sender_id, to_routing_path="reply"),
            msg_meta=MessageMeta(from_agent_name=sender_id),
        )

    if kind == "person.notify":
        # Legacy test user queues only received Task / TaskQuery replies, not UserNotification banners.
        return None
    return None


class LiveNatsChannel:
    def __init__(self, *, team_id: str) -> None:
        self.team_id = team_id
        config = nats_transport_config_from_env(name=f"live-boundary-{new_id_suffix()}")
        self.named_agent_type_queue_map = {
            named_type: f"{team_id}_{named_type}"
            for named_type in _LIVE_NAMED_TYPES
        }
        self.adapter = NatsTransportAdapter(
            config=config,
            team_id=team_id,
            logger=logging.getLogger("LiveNatsChannel"),
        )
        self._connected = False
        self._p1_stop = asyncio.Event()
        self._p1_streams: set[str] = set()
        self._p1_team_services: object | None = None
        self._p1_storage_settings: object | None = None
        self._p1_lead_storage_settings: object | None = None
        self._p1_agents: dict[str, UniversalAgent] = {}
        self._p1_agent_handles: dict[str, object] = {}
        self._p1_reply_queues: dict[str, LiveNatsQueue] = {}
        self._p1_default_reply_queue: LiveNatsQueue | None = None
        self._p1_task_reply_queue: dict[str, LiveNatsQueue] = {}
        self._p1_reply_subs: list[object] = []
        self._p1_reply_tasks: list[asyncio.Task] = []
        self._p1_edge_subscribed = False
        self._p1_agent_reply_subscribed: set[str] = set()
        self._p1_blob_store: object | None = None
        self._p1_tmp_dir: tempfile.TemporaryDirectory | None = None
        self._p1_prev_verifier: object | None = None
        self._p1_installed_verifier = False

    def _p1_enabled(self) -> bool:
        from custom_agents.agent_host import AgentProcessHost
        from custom_agents.agent_requests import process_host

        if isinstance(process_host(), AgentProcessHost):
            return False
        return bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,23}", self.team_id))

    async def connect(self) -> None:
        if not self._connected:
            await self.adapter.connect()
            self._connected = True
            _ACTIVE_P1_CHANNELS[self.team_id] = self
            if self._p1_enabled():
                from access_control.authority_verifier import (
                    AuthorityTokenVerifier,
                    get_process_verifier,
                    set_process_verifier,
                )
                from tests.broker_access_support import (
                    broker_people_store,
                    broker_trust_store,
                )
                from tests.protocol1_work_support import InMemoryProtocol1BlobStore

                if self._p1_blob_store is None:
                    self._p1_blob_store = InMemoryProtocol1BlobStore(self.team_id)
                if get_process_verifier() is None:
                    self._p1_prev_verifier = None
                    set_process_verifier(
                        AuthorityTokenVerifier(broker_trust_store(), people=broker_people_store())
                    )
                    self._p1_installed_verifier = True

    async def _ensure_p1_team_services(self) -> None:
        if self._p1_team_services is not None or not self._p1_enabled():
            return
        from tests.live_protocol1_work_support import (
            ensure_live_protocol1_streams,
            start_live_team_services_custody,
        )

        storage = self._p1_lead_storage_settings or self._p1_storage_settings
        if storage is None:
            self._p1_tmp_dir = tempfile.TemporaryDirectory(prefix="ua_live_p1_ts_")
            storage = resolve_storage_settings(
                {"backend": "sqlite", "sqlite": {"path": str(Path(self._p1_tmp_dir.name) / "ts.db")}}
            )
        js = self.adapter._js
        assert js is not None
        created = await ensure_live_protocol1_streams(
            js, self.team_id, create_team_view=True
        )
        self._p1_streams.update(created)
        self._p1_team_services = await start_live_team_services_custody(
            js,
            team_id=self.team_id,
            storage_settings=storage,
            nc=self.adapter.nats_connection,
        )

    async def _start_p1_reply_consumer(self, *, sub: object, queue: LiveNatsQueue | None) -> None:
        from nats.errors import TimeoutError as NatsTimeoutError

        async def _loop() -> None:
            while not self._p1_stop.is_set():
                try:
                    msgs = await sub.fetch(batch=8, timeout=0.25)  # type: ignore[attr-defined]
                except (asyncio.TimeoutError, NatsTimeoutError):
                    continue
                except Exception:
                    if self._p1_stop.is_set():
                        break
                    await asyncio.sleep(0.05)
                    continue
                for msg in msgs:
                    with contextlib.suppress(Exception):
                        frame = json.loads(msg.data.decode("utf-8"))
                        env = _decode_p1_reply_frame(frame, self._p1_blob_store)
                        if env is not None:
                            tid = str((frame.get("body") or {}).get("task_id") or "")
                            target_q = queue or self._p1_task_reply_queue.get(tid) or self._p1_default_reply_queue
                            if target_q is not None:
                                await target_q.push(env)
                    with contextlib.suppress(Exception):
                        await msg.ack()

        self._p1_reply_subs.append(sub)
        self._p1_reply_tasks.append(asyncio.create_task(_loop()))

    async def _ensure_p1_edge_reply(self) -> None:
        if self._p1_edge_subscribed or not self._p1_enabled():
            return
        from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy

        from custom_messages.wire.queues import edge_consumer, edge_stream_name
        from custom_transport.protocol1.contract_files import (
            transport as contract_transport,
        )
        from tests.live_protocol1_work_support import ensure_live_protocol1_streams

        js = self.adapter._js
        assert js is not None
        created = await ensure_live_protocol1_streams(js, self.team_id)
        self._p1_streams.update(created)
        tr = contract_transport()
        cons = edge_consumer(tr, self.team_id, "web")
        sub = await js.pull_subscribe(
            cons.config["filter_subject"],
            durable=cons.config["durable_name"],
            stream=edge_stream_name(tr, self.team_id),
            config=ConsumerConfig(
                durable_name=cons.config["durable_name"],
                filter_subject=cons.config["filter_subject"],
                ack_policy=AckPolicy.EXPLICIT,
                deliver_policy=DeliverPolicy.ALL,
            ),
        )
        self._p1_edge_subscribed = True
        await self._start_p1_reply_consumer(sub=sub, queue=None)

    async def _ensure_p1_agent_reply(self, route_name: str, queue: LiveNatsQueue) -> None:
        if route_name in self._p1_agent_reply_subscribed or not self._p1_enabled():
            return
        from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy

        from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
        from custom_messages.wire.queues import agent_consumers
        from custom_transport.protocol1.contract_files import (
            transport as contract_transport,
        )
        from tests.live_protocol1_work_support import ensure_live_protocol1_streams

        js = self.adapter._js
        assert js is not None
        tr = contract_transport()
        try:
            inbox_cons = next(
                c
                for c in agent_consumers(tr, self.team_id, route_name, DEFAULT_PARTITION_COUNT)
                if c.config["durable_name"].startswith("agent~")
            )
        except ValueError:
            return
        created = await ensure_live_protocol1_streams(js, self.team_id, agent_ids=(route_name,))
        self._p1_streams.update(created)
        sub = await js.pull_subscribe(
            inbox_cons.config["filter_subject"],
            durable=inbox_cons.config["durable_name"],
            stream=inbox_cons.stream,
            config=ConsumerConfig(
                durable_name=inbox_cons.config["durable_name"],
                filter_subject=inbox_cons.config["filter_subject"],
                ack_policy=AckPolicy.EXPLICIT,
                deliver_policy=DeliverPolicy.ALL,
            ),
        )
        self._p1_agent_reply_subscribed.add(route_name)
        await self._start_p1_reply_consumer(sub=sub, queue=queue)

    async def attach_agent(self, agent: UniversalAgent) -> None:
        if not self._p1_enabled():
            return
        self._p1_agents[str(agent.id)] = agent
        # Mirror AgentProcessHost's live team directory so workers can resolve TeamArchitect -> lead agent_id.
        from types import SimpleNamespace as _SimpleNamespace

        for a_id, a_obj in list(self._p1_agents.items()):
            known = getattr(a_obj, "known_agents", None)
            agent_map = getattr(known, "agent_map", None)
            if not isinstance(agent_map, dict):
                continue
            for other_id, other_obj in list(self._p1_agents.items()):
                agent_map[other_id] = _SimpleNamespace(
                    agent_id=other_id,
                    name=getattr(other_obj, "name", other_id),
                    named_agent_type=getattr(other_obj, "named_agent_type", None),
                    is_team_lead=bool(getattr(other_obj, "is_team_lead", False)),
                )
        storage = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
        if storage is not None:
            if getattr(agent, "is_team_lead", False):
                self._p1_lead_storage_settings = storage
            elif self._p1_storage_settings is None:
                self._p1_storage_settings = storage
        if agent.protocol1.work_bridge is not None:
            # Already attached (for example by protocol1_team / AgentProcessHost).
            return
        from tests.live_protocol1_work_support import (
            ensure_live_protocol1_streams,
            start_live_agent_protocol1_work,
        )

        js = agent.ensure_nats_transport_adapter()._js
        assert js is not None
        is_lead = bool(getattr(agent, "is_team_lead", False))
        pool_types: tuple[str, ...] = ()
        if not is_lead and getattr(agent, "named_agent_type", None):
            pool_types = (str(agent.named_agent_type),)
        else:
            pool_types = tuple(getattr(agent, "named_agent_type_queue_map", {}).keys())
        created = await ensure_live_protocol1_streams(
            js,
            self.team_id,
            agent_ids=(str(agent.id),),
            pool_types=pool_types,
            create_team_view=True,
        )
        self._p1_streams.update(created)
        handle = await start_live_agent_protocol1_work(
            agent,
            js=js,
            default_edge="web",
            blob_store=self._p1_blob_store,  # type: ignore[arg-type]
            subscribe_inbox=True,
            enable_custody=True,
            subscribe_control=True,
            subscribe_pool=not is_lead,
        )
        self._p1_agent_handles[str(agent.id)] = handle
        agent._live_p1_handle = handle  # type: ignore[attr-defined]
        original_exit = agent.exit_agent

        async def _exit_with_p1_cleanup() -> None:
            p1_handle = getattr(agent, "_live_p1_handle", None)
            if p1_handle is not None:
                agent._live_p1_handle = None  # type: ignore[attr-defined]
                with contextlib.suppress(Exception):
                    await p1_handle.stop()
            await original_exit()

        object.__setattr__(agent, "exit_agent", _exit_with_p1_cleanup)
        if is_lead:
            await self._ensure_p1_team_services()

    async def close(self) -> None:
        _ACTIVE_P1_CHANNELS.pop(self.team_id, None)
        self._p1_stop.set()
        for task in list(self._p1_reply_tasks):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._p1_reply_tasks.clear()
        for sub in list(self._p1_reply_subs):
            with contextlib.suppress(Exception):
                await sub.unsubscribe()  # type: ignore[attr-defined]
        self._p1_reply_subs.clear()
        for handle in list(self._p1_agent_handles.values()):
            with contextlib.suppress(Exception):
                await handle.stop()  # type: ignore[attr-defined]
        self._p1_agent_handles.clear()
        if self._p1_team_services is not None:
            with contextlib.suppress(Exception):
                await self._p1_team_services.stop()  # type: ignore[attr-defined]
            self._p1_team_services = None
        if self._p1_streams and self.adapter._js is not None:
            from tests.live_protocol1_work_support import delete_live_protocol1_streams

            await delete_live_protocol1_streams(self.adapter._js, list(self._p1_streams))
            self._p1_streams.clear()
        if self._p1_tmp_dir is not None:
            with contextlib.suppress(Exception):
                self._p1_tmp_dir.cleanup()
            self._p1_tmp_dir = None
        if self._p1_installed_verifier:
            from access_control.authority_verifier import set_process_verifier

            set_process_verifier(None)
            self._p1_installed_verifier = False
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
        self._p1_reply_queues[name] = queue
        self._p1_default_reply_queue = queue
        should_subscribe = (
            durable
            or auto_delete
            or "gateway" in name
            or name.endswith("_user_interact_queue")
        )
        if should_subscribe and self._p1_enabled():
            await self._ensure_p1_edge_reply()
            await self._ensure_p1_agent_reply(name, queue)
        return queue

    async def publish(self, routing_key: str, envelope: MessageEnvelope) -> None:
        await self.connect()
        content = envelope.msg_content
        if self._p1_enabled() and isinstance(content, Task) and content.task_type == MessageMetaType.REQUEST:
            from tests.live_protocol1_work_support import (
                ensure_live_protocol1_streams,
                live_agent_identity,
                publish_live_protocol1_task_request,
            )

            await self._ensure_p1_team_services()
            js = self.adapter._js
            assert js is not None
            meta = envelope.msg_meta or MessageMeta()
            header = envelope.msg_header
            gw_ctx = getattr(meta, "gateway_context", None)
            person_id = str(getattr(gw_ctx, "canonical_user_id", None) or "usr_live_test_user")
            delivery_ref = str(getattr(gw_ctx, "delivery_ref", None) or ("dr_" + "L" * 43))
            reply_route = str(getattr(header, "response_routing_key", None) or "")
            if reply_route and reply_route in self._p1_reply_queues:
                self._p1_task_reply_queue[content.task_id] = self._p1_reply_queues[reply_route]

            # Determine whether routing_key targets a worker pool or a specific agent.
            pool_type: str | None = None
            for ntype, qname in self.named_agent_type_queue_map.items():
                if routing_key == qname:
                    pool_type = ntype
                    break
            if pool_type is None and meta.to_named_agent_type and routing_key == f"{self.team_id}_{meta.to_named_agent_type}":
                pool_type = str(meta.to_named_agent_type)

            if pool_type is not None:
                from tests.live_protocol1_work_support import broker_scheduler_identity

                created = await ensure_live_protocol1_streams(js, self.team_id, pool_types=(pool_type,))
                self._p1_streams.update(created)
                is_timer = meta.requester_type == RequesterType.TIMER_REQUESTER
                sched_id = (
                    str(getattr(gw_ctx, "scheduled_job_id", None) or f"sched_{content.task_id}")
                    if is_timer
                    else None
                )
                raw_sender = str(getattr(header, "from_agent_id", None) or "requester_lead")
                reply_id = reply_route or raw_sender
                # SEC-2 requires issuer_agent == reply_to.id for agent-bound task.request copies;
                # when a live test declares a synthetic reply queue, sign as that reply agent id.
                sender_agent_id = (
                    None
                    if is_timer
                    else (reply_id if reply_id in self._p1_reply_queues else raw_sender)
                )
                sender_identity = (
                    broker_scheduler_identity(self.team_id)
                    if is_timer
                    else live_agent_identity(
                        self.team_id, str(sender_agent_id), is_lead=True, agent_type="TeamArchitect"
                    )
                )
                if reply_id in self._p1_reply_queues:
                    await self._ensure_p1_agent_reply(reply_id, self._p1_reply_queues[reply_id])
                await publish_live_protocol1_task_request(
                    js=js,
                    team_id=self.team_id,
                    manager_id=pool_type,
                    task_id=content.task_id,
                    instructions=str(content.problem_statement or ""),
                    delivery_ref=delivery_ref,
                    conversation_id=meta.conversation_id,
                    person_id=person_id,
                    copy_to_team=True,
                    target_kind="pool",
                    parent_task_id=content.parent_task_id,
                    root_task_id=content.parent_task_id or content.task_id,
                    origin="schedule_run" if is_timer else "delegation",
                    time_zone=str(meta.request_timezone or "America/Chicago"),
                    reply_target="agent",
                    reply_id=reply_id,
                    sender_identity=sender_identity,
                    sender_agent=sender_agent_id,
                    schedule_id=sched_id,
                )
                return

            created = await ensure_live_protocol1_streams(js, self.team_id, agent_ids=(routing_key,))
            self._p1_streams.update(created)
            target_agent = self._p1_agents.get(routing_key)
            target_is_worker = target_agent is not None and not bool(getattr(target_agent, "is_team_lead", True))
            if target_is_worker or content.parent_task_id is not None:
                from tests.live_protocol1_work_support import broker_scheduler_identity

                is_timer = meta.requester_type == RequesterType.TIMER_REQUESTER
                sched_id = (
                    str(getattr(gw_ctx, "scheduled_job_id", None) or f"sched_{content.task_id}")
                    if is_timer
                    else None
                )
                raw_sender = str(getattr(header, "from_agent_id", None) or "requester_lead")
                reply_id = reply_route or raw_sender
                # SEC-2 requires issuer_agent == reply_to.id for agent-bound task.request copies;
                # when a live test declares a synthetic reply queue, sign as that reply agent id.
                sender_agent_id = (
                    None
                    if is_timer
                    else (reply_id if reply_id in self._p1_reply_queues else raw_sender)
                )
                sender_identity = (
                    broker_scheduler_identity(self.team_id)
                    if is_timer
                    else live_agent_identity(
                        self.team_id, str(sender_agent_id), is_lead=True, agent_type="TeamArchitect"
                    )
                )
                if reply_id in self._p1_reply_queues:
                    await self._ensure_p1_agent_reply(reply_id, self._p1_reply_queues[reply_id])
                await publish_live_protocol1_task_request(
                    js=js,
                    team_id=self.team_id,
                    manager_id=routing_key,
                    task_id=content.task_id,
                    instructions=str(content.problem_statement or ""),
                    delivery_ref=delivery_ref,
                    conversation_id=meta.conversation_id,
                    person_id=person_id,
                    copy_to_team=True,
                    target_kind="agent",
                    parent_task_id=content.parent_task_id,
                    root_task_id=content.parent_task_id or content.task_id,
                    origin="schedule_run" if is_timer else "delegation",
                    time_zone=str(meta.request_timezone or "America/Chicago"),
                    reply_target="agent",
                    reply_id=reply_id,
                    sender_identity=sender_identity,
                    sender_agent=sender_agent_id,
                    schedule_id=sched_id,
                )
                return

            await self._ensure_p1_edge_reply()
            await publish_live_protocol1_task_request(
                js=js,
                team_id=self.team_id,
                manager_id=routing_key,
                task_id=content.task_id,
                instructions=str(content.problem_statement or ""),
                delivery_ref=delivery_ref,
                conversation_id=meta.conversation_id,
                person_id=person_id,
                edge_id="web",
                copy_to_team=True,
                time_zone=str(meta.request_timezone or "America/Chicago"),
                parallel_thread=bool(getattr(gw_ctx, "parallel_thread", False)),
            )
            return

        if self._p1_enabled() and isinstance(content, TaskQuery) and content.query_type == MessageMetaType.RESPONSE:
            from tests.live_protocol1_work_support import (
                publish_live_protocol1_task_answer,
            )

            js = self.adapter._js
            assert js is not None
            gw_ctx = getattr(envelope.msg_meta, "gateway_context", None)
            person_id = str(getattr(gw_ctx, "canonical_user_id", None) or "usr_live_test_user")
            parent_tid = str(content.parent_task_id or "")
            root_tid = parent_tid
            target_agent = self._p1_agents.get(routing_key)
            if target_agent is not None and parent_tid:
                info = target_agent.task_manager.get_task_info(parent_tid)
                if info is not None:
                    bound = getattr(
                        getattr(getattr(info.meta, "gateway_context", None), "task_context", None),
                        "bound_to",
                        None,
                    )
                    if bound is not None and getattr(bound, "id", None):
                        root_tid = str(bound.id)
                    elif getattr(info, "root_task_id", None):
                        root_tid = str(info.root_task_id)
            await publish_live_protocol1_task_answer(
                js=js,
                team_id=self.team_id,
                manager_id=routing_key,
                task_id=parent_tid,
                root_task_id=root_tid,
                question_id=str(content.task_query_id or ""),
                text=str(content.message or ""),
                person_id=person_id,
                selected_choice_ids=tuple(content.selected_choice_ids or ()),
            )
            return

        if self._p1_enabled() and isinstance(content, Task) and content.task_type == MessageMetaType.RESPONSE:
            from custom_agents.protocol1_work import build_task_result_body
            from custom_transport.protocol1.live import utc_now
            from protocol1_durable.durable_outbox import sign_durable_frame
            from tests.broker_access_support import TEST_INSTALLATION
            from tests.live_protocol1_work_support import (
                ensure_live_protocol1_streams,
                live_agent_identity,
            )

            js = self.adapter._js
            assert js is not None
            await self._ensure_p1_team_services()
            created = await ensure_live_protocol1_streams(js, self.team_id, agent_ids=(routing_key,))
            self._p1_streams.update(created)
            sender_id = str(getattr(envelope.msg_header, "from_agent_id", None) or "worker_sim")
            sender_identity = live_agent_identity(
                self.team_id, sender_id, is_lead=False, agent_type="WebResearchAgent"
            )
            body = build_task_result_body(
                task=content,
                delivery_ref=None,
                conversation_id=getattr(envelope.msg_meta, "conversation_id", None),
                custody_version=1,
                require_delivery_ref=False,
            )
            now = utc_now()
            signed = sign_durable_frame(
                identity=sender_identity,
                kind="task.result",
                body=body,
                audience={"installation": TEST_INSTALLATION, "team": self.team_id, "target": "agent", "id": routing_key},
                team=self.team_id,
                agent=sender_id,
                issued_at=now,
            )
            await js.publish(signed.subject, signed.frame_bytes, headers=signed.headers)
            return

        if self._p1_enabled() and isinstance(content, AfterActionReport):
            from custom_agents.protocol1_delegation import build_lessons_report_body
            from custom_transport.protocol1.live import utc_now
            from protocol1_durable.durable_outbox import sign_durable_frame
            from tests.broker_access_support import TEST_INSTALLATION
            from tests.live_protocol1_work_support import (
                ensure_live_protocol1_streams,
                live_agent_identity,
            )

            js = self.adapter._js
            assert js is not None
            await self._ensure_p1_team_services()
            created = await ensure_live_protocol1_streams(js, self.team_id, agent_ids=(routing_key,))
            self._p1_streams.update(created)
            sender_id = str(getattr(envelope.msg_header, "from_agent_id", None) or "worker_aar")
            sender_identity = live_agent_identity(
                self.team_id, sender_id, is_lead=False, agent_type="WebResearchAgent"
            )
            # Ensure sender holds custody for source_task_id if not yet recorded in team_services_task_custody.
            src_tid = str(content.source_task_id or content.parent_task_id or "")
            if src_tid and self._p1_team_services is not None:
                from custom_transport.protocol1.authority_tokens import root_task_token
                from tests.broker_access_support import (
                    broker_gateway_identity,
                    broker_person_ref,
                )
                from tests.scheduled_run_support import seed_test_task_custody

                repo = self._p1_team_services.custody_service._repository  # type: ignore[attr-defined]
                if repo.get(self.team_id, src_tid) is None:
                    gw_ctx = getattr(envelope.msg_meta, "gateway_context", None)
                    person_id = str(getattr(gw_ctx, "canonical_user_id", None) or "")
                    p_ref = broker_person_ref(person_id) if person_id else None
                    resolved_root = str(content.parent_task_id or src_tid)
                    auth_tok = None
                    if p_ref is not None:
                        auth_tok = root_task_token(
                            broker_gateway_identity(self.team_id),
                            team=self.team_id,
                            root_task_id=resolved_root,
                            request_id=f"req_{resolved_root}",
                            person_ref=p_ref,
                            issued=utc_now(),
                        )
                    seed_test_task_custody(
                        repo,
                        team_id=self.team_id,
                        task_id=src_tid,
                        holder_agent_id=sender_id,
                        root_task_id=resolved_root,
                        parent_task_id=content.parent_task_id,
                        person_ref=p_ref,
                        authority_token=auth_tok,
                    )
            body = build_lessons_report_body(content, task_id=src_tid or None)
            now = utc_now()
            raw_ts = getattr(envelope.msg_header, "timestamp", None)
            if isinstance(raw_ts, str) and raw_ts.strip():
                with contextlib.suppress(ValueError):
                    now = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            signed = sign_durable_frame(
                identity=sender_identity,
                kind="task.report",
                body=body,
                audience={"installation": TEST_INSTALLATION, "team": self.team_id, "target": "agent", "id": routing_key},
                team=self.team_id,
                agent=sender_id,
                issued_at=now,
            )
            await js.publish(signed.subject, signed.frame_bytes, headers=signed.headers)
            return

        raise AssertionError(
            f"Unsupported non-protocol-1 envelope in LiveNatsChannel.publish: {type(content).__name__}"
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
    channel = _ACTIVE_P1_CHANNELS.get(str(agent.team_id))
    if channel is not None:
        await channel.attach_agent(agent)
    return task


async def _stop_agents(agent_tasks: list[tuple[UniversalAgent, asyncio.Task]]) -> None:
    for agent, _ in agent_tasks:
        handle = getattr(agent, "_live_p1_handle", None)
        if handle is not None:
            with contextlib.suppress(Exception):
                await handle.stop()
            agent._live_p1_handle = None  # type: ignore[attr-defined]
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
    team_id = new_id("mgr_esc")
    manager_id = new_id("manager")
    worker_id = new_id("internal")
    worker_task_id = new_id("worker_schedule")
    manager_route = f"{team_id}_{TEAM_ARCHITECT_AGENT_TYPE}"
    worker_route = f"{team_id}_InternalImprovementAgent"
    user_route = new_id("usr_mgr_esc")
    # Stand in for this team's configured gateway route. The worker's reply
    # route is deliberately different, so a question sent there cannot pass.
    monkeypatch.setattr("runtime_settings.message_routing.person_chat_route", lambda *args, **kwargs: user_route)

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

        from access_control.authority_verifier import (
            AuthorityTokenVerifier,
            use_process_verifier,
        )
        from tests.broker_access_support import broker_people_store, broker_trust_store

        with (
            use_process_verifier(
                AuthorityTokenVerifier(broker_trust_store(), people=broker_people_store())
            ),
            patch(
                "custom_agents.strands_agent.Agent",
                side_effect=[manager_llm, worker_llm],
            ),
            patch(
                "custom_agents.strands_agent.UniversalAgent.configure_model",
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
            original_admit_replay = manager.deferred_inbox.admit_with_replay

            async def recording_admit_replay(envelope, *args, **kwargs):
                manager_received_envelopes.append(envelope)
                return await original_admit_replay(envelope, *args, **kwargs)

            object.__setattr__(manager.deferred_inbox, "admit_with_replay", recording_admit_replay)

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
                        msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER, msg_correlation_id=question.msg_meta.msg_correlation_id, conversation_id=question.msg_meta.conversation_id),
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
        requester_type=RequesterType.AGENT_REQUESTER,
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
    action = manager.task_manager.plan_coordinator.record_plan_action(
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
    record_publication(
        manager,
        subtask_id=subtask_id,
        parent_task_id=parent_task_id,
        named_agent_type=specialist_type,
        target_agent_name=None,
        publish_sequence=None,
    )
    outbound_subtask = delegation_runtime._task_request_transport_copy(subtask)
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
        from custom_messages.contracts.delegated_work_v1 import DelegatedTaskClaimedV1
        from custom_tools.comms_tools import TeamComms

        publish = TeamComms.send_message

        async def publish_without_claim(self, message, *args, **kwargs):
            if isinstance(message.msg_content, DelegatedTaskClaimedV1):
                raise TimeoutError("Admission claim could not be published.")
            return await publish(self, message, *args, **kwargs)

        monkeypatch.setattr(TeamComms, "send_message", publish_without_claim)
    team_id = new_id("st")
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
                "custom_agents.strands_agent.UniversalAgent.configure_model",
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
                            manager.task_manager.after_action_report_coordinator.list_after_action_report_reviews(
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
                manager_plan_id = manager.task_manager.plan_coordinator.get_task_plan_id(parent_task_id)
                assert manager_plan_id
                assert "plan_id" not in manager_parent["task"].model_dump()
                manager_plan = manager.task_manager.plan_coordinator.get_plan(manager_plan_id)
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
                assert web.task_manager.plan_coordinator.get_task_plan_id(research_task_id) is None
                assert code.task_manager.plan_coordinator.get_task_plan_id(code_task_id) is None
                web_plan = web.task_manager.plan_coordinator.get_plan(manager_plan_id)
                code_plan = code.task_manager.plan_coordinator.get_plan(manager_plan_id)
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
                    manager.task_manager.after_action_report_coordinator.list_after_action_report_reviews(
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
                        for row in manager.stores.schedule_store.get_all()
                    )
                )
                schedules = manager.stores.schedule_store.get_all()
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
    team_id = new_id("restart")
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
                "custom_agents.strands_agent.UniversalAgent.configure_model",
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
                        requester_type=RequesterType.AGENT_REQUESTER,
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


def _launched_lead_lookup(team_id: str):
    """What a launcher-started lead has for a by-name lookup: a message host whose read view has nobody by that name.

    These tests' lead runs without a message host, and such a lead refuses a delegation by name
    with its own reason before looking the worker up (``custom_agents.team_directory.
    live_named_agent``; unit tests cover that). Here the subject is a worker that is not running.
    """

    from custom_transport.protocol1.team_agents import TeamAgents

    view = TeamAgents(None, team_id)
    view.ready.set()
    return (patch("custom_agents.agent_requests.cannot_ask", return_value=None),
            patch("custom_agents.agent_requests.team_view", return_value=view))
