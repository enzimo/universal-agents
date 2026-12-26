"""A message sent into a busy thread is guidance for that thread's request.

A thread runs one request at a time. These tests run the real gateway (its
SQLite store and request handling) and a real team lead (``UniversalAgent``
with its own task store) over a live NATS server, and check where each later
message in the thread goes. Only the lead's model is scripted, so a test
controls when a model turn starts and ends; the secure tool broker is stubbed
in the credential-form case because the broker is a separate service.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from live_nats_client import resolve_live_transport_settings

from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_agents.structured_llm_messages import (
    SecureCredentialCollectionAction,
    StructuredAgentTurnDecision,
    StructuredTaskPayload,
    TaskResponseAction,
)
from custom_agents.task_steering_runtime import saved_proactive_guidance
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import MessageMetaType, TaskSteeringStatus, TaskSteeringType
from id_generation import new_id
from runtime_settings.instance_config import GatewayInstanceConfig
from tests.test_live_multi_agent_state_boundaries import (
    _agent,
    _start_agent,
    _stop_agents,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.integration,
    pytest.mark.live,
    pytest.mark.nats,
]

logger = logging.getLogger(__name__)
# Generous: the lead's SQLite store can be slow on shared test storage.
WAIT_SECONDS = 120.0


def _answer(text: str) -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            TaskResponseAction(
                task=StructuredTaskPayload(task_type=MessageMetaType.RESPONSE, answer=text)
            )
        ]
    )


def _credential_form() -> StructuredAgentTurnDecision:
    return StructuredAgentTurnDecision(
        actions=[
            SecureCredentialCollectionAction(
                secure_credential_collection_request=SecureCredentialCollectionRequest(
                    service_name="Example",
                    credential_key="example_login",
                    purpose="Sign in to Example for the report.",
                )
            )
        ]
    )


@dataclass
class _Turn:
    """One scripted lead model turn, chosen by ``marker`` appearing in its prompt."""

    marker: str
    decision: StructuredAgentTurnDecision
    release: asyncio.Event | None = None
    started: asyncio.Event = field(default_factory=asyncio.Event)
    prompt: str | None = None


class _ScriptedLead:
    """Stands in for the lead's Strands agent.

    Each invocation takes the first unused turn whose marker is in the prompt,
    so an unexpected turn (such as guidance turned into a separate request)
    shows up in ``unexpected`` instead of shifting the script.
    """

    def __init__(self, *turns: _Turn) -> None:
        self.turns = list(turns)
        self.messages: list[object] = []
        self.unexpected: list[str] = []

    async def invoke_async(self, prompt: object, **_: object) -> object:
        prompt_text = (
            prompt
            if isinstance(prompt, str)
            else "\n".join(str(block.get("text", "")) for block in prompt if isinstance(block, dict))
            if isinstance(prompt, list)
            else str(prompt)
        )
        turn = next(
            (item for item in self.turns if item.prompt is None and item.marker in prompt_text),
            None,
        )
        if turn is None:
            self.unexpected.append(prompt_text)
            decision = _answer("Unexpected turn.")
        else:
            turn.prompt = prompt_text
            turn.started.set()
            if turn.release is not None:
                await turn.release.wait()
            decision = turn.decision
        return type("Result", (), {"structured_output": decision, "__str__": lambda self: decision.model_dump_json()})()


@dataclass
class _Gateway:
    """One running gateway process over the shared store, with its outbound traffic recorded."""

    gateway: UserGateway
    held_statuses: list[MessageEnvelope]
    deliver_inbound: Callable[[MessageEnvelope], object]
    p1_handle: object = None


@dataclass
class _Team:
    tmp_path: Path
    config: GatewayInstanceConfig
    lead: object
    lead_model: _ScriptedLead
    js: object = None
    published_tasks: list[MessageEnvelope] = field(default_factory=list)
    published_steering: list[MessageEnvelope] = field(default_factory=list)
    steering_statuses: list[MessageEnvelope] = field(default_factory=list)
    # Task ids of the lead's final replies (Task responses) the gateway received.
    final_replies: list[str] = field(default_factory=list)
    hold_steering_status: bool = False
    current: _Gateway | None = None

    @property
    def gateway(self) -> UserGateway:
        assert self.current is not None
        return self.current.gateway

    async def start_gateway(self) -> UserGateway:
        from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
        from custom_transport.protocol1.delivery_refs import ensure_delivery_ref_key
        from tests.live_protocol1_work_support import start_live_gateway_protocol1_work

        ensure_delivery_ref_key(self.config.layout)
        gateway = UserGateway(
            self.config,
            state_store=GatewayStateStore(str(self.tmp_path / "gateway.db")),
        )
        client = gateway._manager_client
        handle_response = client.handle_response

        def record_p1_request(dispatch: object) -> None:
            self.published_tasks.append(
                MessageEnvelope(
                    msg_content=Task(
                        task_id=dispatch.task_id,
                        task_type=MessageMetaType.REQUEST,
                        problem_statement=dispatch.instructions,
                    ),
                    msg_header=MessageHeader(
                        from_agent_id="gateway",
                        to_routing_path=self.config.manager.manager_agent_id,
                    ),
                    msg_meta=MessageMeta(
                        msg_correlation_id=dispatch.correlation_id,
                        conversation_id=dispatch.conversation_id,
                        gateway_context=GatewayContext(
                            delivery_ref=dispatch.delivery_ref,
                            canonical_user_id=self.config.user.canonical_user_id,
                        ),
                    ),
                )
            )

        async def hold_statuses(envelope: MessageEnvelope) -> None:
            content = envelope.msg_content
            if isinstance(content, Task) and content.task_type == MessageMetaType.RESPONSE:
                self.final_replies.append(content.task_id)
            await handle_response(envelope)

        client.handle_response = hold_statuses
        await gateway.connect(start_services=False)
        p1_handle = await start_live_gateway_protocol1_work(
            gateway,
            js=self.js,
            edge_id="web",
            on_task_request_enqueued=record_p1_request,
        )
        orig_request = gateway._team_commands.request

        async def _recording_team_request(
            kind: str,
            body: dict[str, object],
            *,
            person_id: str,
            request_id: str | None = None,
            person_ref: str | None = None,
            attempts: int | None = None,
        ) -> dict[str, object]:
            if kind == "tasks.steer":
                from assistant_gateway.application.team_commands import (
                    TeamServicesNoAnswer,
                )

                held_rec = gateway.request_repository.get_held_guidance(request_id) if request_id else None
                target_corr = held_rec.target_correlation_id if held_rec is not None else None
                steering_env = MessageEnvelope(
                    msg_content=TaskSteering(
                        steering_id=request_id or "",
                        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
                        target_task_id=str(body.get("task_id") or ""),
                        target_correlation_id=target_corr,
                        guidance_text=str(body.get("text") or ""),
                    ),
                    msg_header=MessageHeader(
                        from_agent_id="gateway",
                        to_routing_path=self.config.manager.manager_agent_id,
                    ),
                    msg_meta=MessageMeta(msg_correlation_id=request_id),
                )
                self.published_steering.append(steering_env)
                reply = await orig_request(
                    kind,
                    body,
                    person_id=person_id,
                    request_id=request_id,
                    person_ref=person_ref,
                    attempts=attempts,
                )
                if self.hold_steering_status:
                    raise TeamServicesNoAnswer("Simulated steering confirmation timeout.")
                if reply.get("outcome") == "ok" and reply.get("state") == "accepted":
                    self.steering_statuses.append(
                        MessageEnvelope(
                            msg_content=TaskSteering(
                                steering_id=request_id or "",
                                steering_type=TaskSteeringType.STATUS,
                                target_task_id=str(body.get("task_id") or ""),
                                target_correlation_id=target_corr,
                                status=TaskSteeringStatus.ACCEPTED,
                            ),
                            msg_header=MessageHeader(
                                from_agent_id="team_services",
                                to_routing_path="gateway",
                            ),
                            msg_meta=MessageMeta(msg_correlation_id=request_id),
                        )
                    )
                return reply
            return await orig_request(
                kind,
                body,
                person_id=person_id,
                request_id=request_id,
                person_ref=person_ref,
                attempts=attempts,
            )

        gateway._team_commands.request = _recording_team_request  # type: ignore[method-assign]
        self.current = _Gateway(gateway, [], handle_response, p1_handle=p1_handle)
        return gateway

    async def stop_gateway(self) -> None:
        if self.current is not None:
            if self.current.p1_handle is not None:
                await self.current.p1_handle.stop()
            await self.current.gateway.close()
            self.current = None

    async def release_held_statuses(self) -> None:
        assert self.current is not None
        self.hold_steering_status = False
        await self.current.gateway._thread_guidance.retry_held()

    def send(self, text: str, *, session_key: str) -> asyncio.Task:
        return asyncio.create_task(
            self.gateway.application.send_user_message(text, session_key=session_key)
        )

    def requests(self, session_key: str):
        return self.gateway.state_store.list_requests_for_session(session_key, limit=50)

    def request_for(self, session_key: str, text: str):
        return next(record for record in self.requests(session_key) if record.request_text == text)

    def root_tasks_named(self, text: str) -> list[Task]:
        return [
            envelope.msg_content
            for envelope in self.published_tasks
            if isinstance(envelope.msg_content, Task)
            and envelope.msg_content.task_type == MessageMetaType.REQUEST
            and text in (envelope.msg_content.problem_statement or "")
        ]

    def steering_with(self, text: str) -> list[tuple[str | None, str | None]]:
        return [
            (envelope.msg_content.target_task_id, envelope.msg_content.target_correlation_id)
            for envelope in self.published_steering
            if envelope.msg_content.guidance_text == text
        ]


@contextlib.asynccontextmanager
async def _team(
    tmp_path: Path,
    *turns: _Turn,
    request_timeout_seconds: float | None = None,
    configure: Callable[[GatewayInstanceConfig], None] | None = None,
    pool_types: tuple[str, ...] = (),
    enable_custody: bool = True,
) -> AsyncIterator[_Team]:
    from access_control.authority_verifier import (
        AuthorityTokenVerifier,
        use_process_verifier,
    )
    from tests.broker_access_support import broker_people_store, broker_trust_store
    from tests.live_protocol1_work_support import (
        delete_live_protocol1_streams,
        ensure_live_protocol1_streams,
        start_live_agent_protocol1_work,
        start_live_team_services_custody,
    )

    team_id = new_id("busy")
    manager_id = new_id("manager")
    lead_model = _ScriptedLead(*turns)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = GatewayInstanceConfig.create(
        instance_name=team_id,
        instance_root=str(tmp_path / "instance"),
        team_id=team_id,
        timezone="UTC",
        manager_agent_id=manager_id,
    )
    config.transport = resolve_live_transport_settings()
    config.delivery.quiet_hours.enabled = False
    if request_timeout_seconds is not None:
        config.manager.request_timeout_seconds = request_timeout_seconds
    if configure is not None:
        configure(config)
    with (
        use_process_verifier(
            AuthorityTokenVerifier(trust=broker_trust_store, people=broker_people_store())
        ),
        patch("custom_agents.strands_agent.Agent", return_value=lead_model),
        patch("custom_agents.strands_agent.UniversalAgent.configure_model", return_value=MagicMock()),
    ):
        lead = _agent(
            agent_id=manager_id,
            name="manager",
            team_id=team_id,
            named_agent_type="TeamArchitect",
            db_path=tmp_path / "manager.db",
            workspace_dir=workspace,
            is_lead=True,
        )
        agents = [(lead, await _start_agent(lead))]
        config_path = tmp_path / "instance.yaml"
        config.save(config_path)
        lead.instance_config_path = str(config_path)
        js = lead.ensure_nats_transport_adapter()._js
        created_streams = await ensure_live_protocol1_streams(
            js, team_id, agent_ids=[manager_id], pool_types=pool_types, create_team_view=enable_custody
        )
        custody_handle = None
        if enable_custody:
            custody_handle = await start_live_team_services_custody(
                js=js, team_id=team_id, storage_settings=lead.task_manager.storage_settings
            )
        lead_p1 = await start_live_agent_protocol1_work(
            lead, js=js, tmp_path=tmp_path, default_edge="web", subscribe_inbox=True, enable_custody=enable_custody
        )
        team = _Team(tmp_path=tmp_path, config=config, lead=lead, lead_model=lead_model, js=js)
        await team.start_gateway()
        try:
            yield team
        finally:
            for turn in turns:
                if turn.release is not None:
                    turn.release.set()
            await team.stop_gateway()
            await lead_p1.stop()
            if custody_handle is not None:
                await custody_handle.stop()
            await delete_live_protocol1_streams(js, created_streams)
            await _stop_agents(agents)


async def _wait_until(predicate: Callable[[], bool], *, timeout: float = WAIT_SECONDS) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("Timed out waiting for the condition.")
        await asyncio.sleep(0.05)


async def _settle(*tasks: asyncio.Task) -> None:
    """Let in-flight sends finish; a send whose wait timed out is not a test failure."""

    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), WAIT_SECONDS)


async def test_guidance_for_a_queued_thread_is_accepted_before_it_starts(
    tmp_path: Path,
) -> None:
    """A busy lead admits the other thread and accepts its guidance without a model slot."""

    hold_other = asyncio.Event()
    hold_bravo = asyncio.Event()
    turns = (
        _Turn("ALPHA-REQUEST", _answer("Alpha finished.")),
        _Turn("XRAY-REQUEST", _answer("Xray finished."), release=hold_other),
        _Turn("BRAVO-REQUEST", _answer("Bravo finished with guidance."), release=hold_bravo),
    )
    async with _team(tmp_path, *turns) as team:
        session_rec = team.gateway.application.start_new_session()
        other_rec = team.gateway.application.start_new_session()
        session = session_rec.session_key
        other = other_rec.session_key
        # New sessions default to Run concurrently on (parallel lanes); turn it off so both
        # threads share the lead's main lane and BRAVO genuinely queues behind XRAY.
        team.gateway.state_store.session_repository.set_session_parallel(
            session, conversation_id=session_rec.conversation_id, parallel_thread=False
        )
        team.gateway.state_store.session_repository.set_session_parallel(
            other, conversation_id=other_rec.conversation_id, parallel_thread=False
        )
        await asyncio.wait_for(team.send("ALPHA-REQUEST", session_key=session), WAIT_SECONDS)
        xray = team.send("XRAY-REQUEST", session_key=other)
        await asyncio.wait_for(turns[1].started.wait(), WAIT_SECONDS)
        bravo = team.send("BRAVO-REQUEST", session_key=session)
        await _wait_until(lambda: bool(team.root_tasks_named("BRAVO-REQUEST")))
        task_b = team.root_tasks_named("BRAVO-REQUEST")[0].task_id
        # Wait for the busy lead to admit and confirm custody of the queued request
        # (without a model slot) so team_services has recorded its holder before steering.
        await _wait_until(
            lambda: (info := team.lead.task_manager.get_task_info(task_b)) is not None
            and not getattr(info, "awaiting_custody", False)
        )

        guidance = await asyncio.wait_for(team.send("BRAVO-GUIDANCE", session_key=session), WAIT_SECONDS)
        logger.warning(
            "guidance behind other work: task_b=%s reply=%r steering=%s new_requests=%s",
            task_b,
            guidance.text,
            team.steering_with("BRAVO-GUIDANCE"),
            [task.task_id for task in team.root_tasks_named("BRAVO-GUIDANCE")],
        )
        guidance_correlation = team.request_for(session, "BRAVO-GUIDANCE").correlation_id
        # The queued request is already known, so guidance is accepted once
        # and is included in its first model turn.
        await team.gateway._thread_guidance.retry_held()
        def statuses():
            return [
                envelope.msg_content.status
                for envelope in team.steering_statuses
                if envelope.msg_meta.msg_correlation_id == guidance_correlation
            ]
        assert statuses() == [TaskSteeringStatus.ACCEPTED]
        assert not turns[2].started.is_set()
        # Wait for the lead's control~ pull receiver to record the durable task.steer on task_b
        # before releasing XRAY so BRAVO consumes it in its first turn rather than mid-turn.
        await _wait_until(
            lambda: bool(team.lead.turn_execution.pending_proactive_task_steering.get(task_b))
            or bool(saved_proactive_guidance(team.lead.task_manager.get_task_info(task_b))[0])
        )
        hold_other.set()
        await asyncio.wait_for(turns[2].started.wait(), WAIT_SECONDS)
        await _wait_until(
            lambda: team.request_for(session, "BRAVO-GUIDANCE").status == "accepted"
        )
        hold_bravo.set()
        await _settle(xray, bravo)

        assert team.root_tasks_named("BRAVO-GUIDANCE") == []
        assert {target for target, _correlation in team.steering_with("BRAVO-GUIDANCE")} == {task_b}
        assert "BRAVO-GUIDANCE" in turns[2].prompt
        assert statuses() == [TaskSteeringStatus.ACCEPTED]
        assert team.lead_model.unexpected == []


def _recording_emit(emit, delivered: list[str]):
    async def record(event):
        delivered.append(event.text)
        return await emit(event)

    return record


def _stub_open_credential_form(gateway: UserGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    """The broker opens the form and the person has not finished it yet."""

    monkeypatch.setattr(
        gateway._secure_broker,
        "create_collection_session",
        AsyncMock(
            return_value={
                "session_id": "broker_session_busy_thread",
                "form_url": "https://broker.example.test/credential-collection/broker_session_busy_thread",
                "status_url": "https://broker.example.test/v1/credential-collection/sessions/broker_session_busy_thread",
                "expires_at": "2099-01-01T00:00:00+00:00",
            }
        ),
    )
    monkeypatch.setattr(gateway._secure_broker, "user_form_url", lambda value: value)

    async def form_still_open(**_: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(gateway._credential_workflow, "poll_session", form_still_open)
