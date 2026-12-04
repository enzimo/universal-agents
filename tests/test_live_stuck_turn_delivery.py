"""Messages still reach an agent whose model call is stuck mid-stream.

A person reported that an agent "sits there" while its model call hangs and
that new messages seem not to reach it. This test holds a real Strands model
call open (the provider stream never finishes), then sends, over real NATS:

- a new task on the agent's protocol 1 work inbox, which must be admitted to the agent's
  visible task queue and acknowledged, not left waiting behind the running turn;
- same-conversation guidance as a signed protocol 1 ``task.steer`` on the agent's control
  queue, which must be accepted while the turn is still running.

Both deliveries must finish before the test releases the provider, under
bounded waits. This checks that the stuck call cannot hold up subscriptions
without treating the shared CI host's scheduling delay as an application
failure. When the stuck call finally ends, the queued task must run next.
"""

import asyncio
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.pending_work_support import idle_runtime_coordinator
from strands import Agent
from strands.models.model import Model

from custom_agents import task_message_runtime
from custom_agents.conversation_store import ConversationStore
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
)
from custom_tools.comms_tools import TeamComms
from tests.live_nats_support import live_nats_adapter as _adapter, live_team_id as _team
from test_turn_action_outbox import _make_agent


class StuckStreamModel(Model):
    """A provider whose stream starts, then sends nothing until released."""

    def __init__(self) -> None:
        self.calls = 0
        self.entered = asyncio.Event()
        self.second_call = asyncio.Event()
        self.release = asyncio.Event()

    def update_config(self, **config):
        pass

    def get_config(self):
        return {"model_id": "local-stuck-provider"}

    async def structured_output(self, *args, **kwargs):
        raise AssertionError("No structured output expected")
        yield

    async def stream(self, *args, **kwargs):
        self.calls += 1
        (self.entered if self.calls == 1 else self.second_call).set()
        yield {"messageStart": {"role": "assistant"}}
        if self.calls == 1:
            await self.release.wait()
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}}
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}


async def _wait_until(predicate, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("Condition was not reached in time.")
        await asyncio.sleep(0.02)


def _chat_task(task_id: str, reply: str, agent_id: str) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=Task(
            task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=task_id
        ),
        msg_header=MessageHeader(
            from_agent_id="gateway", to_routing_path=agent_id, response_routing_key=reply
        ),
        msg_meta=MessageMeta(
            msg_correlation_id=f"corr_{task_id}",
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=True,
            gateway_context=GatewayContext(canonical_user_id="owner"),
        ),
    )


@pytest.mark.live
@pytest.mark.integration
@pytest.mark.nats
@pytest.mark.asyncio
async def test_new_messages_reach_agent_while_model_stream_is_stuck(tmp_path, monkeypatch):
    team = _team("stuck")
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"), max_queued_top_level_tasks=10)
    manager.set_owner_identity("lead", "Lead", team, "TeamArchitect")
    agent = _make_agent(tmp_path, task_manager=manager)
    agent.team_id = team
    agent.task_manager.set_owner_identity(agent.id, "Lead", team, "TeamArchitect")
    adapter = _adapter(team)
    provider = StuckStreamModel()
    sdk = Agent(model=provider, callback_handler=None)
    completed: list[str] = []

    async def real_sdk_turn(content, header, meta):
        # The runner bound the task's work record (runtime_context.task_work).
        agent._set_active_execution_context(content.task_id)
        try:
            sdk.messages.clear()
            await sdk.invoke_async(content.problem_statement)
            return content.model_copy(
                update={"task_type": MessageMetaType.RESPONSE, "answer": "done"}
            )
        finally:
            agent._clear_active_execution_context()

    async def complete(_agent, task_id, _task_info, _result):
        completed.append(task_id)
        await manager.operations_runtime.run(
            manager.complete_task, task_id, datetime.now(timezone.utc).isoformat()
        )

    agent._llm_turn_executor = SimpleNamespace(process_llm_interaction=real_sdk_turn)
    agent._strands_agent = sdk
    agent._conversation_store = ConversationStore(db_path=str(tmp_path / "conversations.db"), artifacts_dir=tmp_path / "conversation_artifacts")
    agent._conversation_summary_generator = SimpleNamespace(summarize_turn=Mock())
    agent._conversation_compactor = SimpleNamespace(compact_if_needed=Mock())
    for name in ("_refresh_self_agent_state", "_notify_context_after_turn"):
        object.__setattr__(agent, name, AsyncMock())
    monkeypatch.setattr(task_message_runtime, "_apply_task_processing_result", complete)
    object.__setattr__(agent, "_drain_due_turn_action_outbox", AsyncMock(return_value=False))
    # No runtime mailbox events: every lane's drain finds none.
    object.__setattr__(agent, "_runtime_coordinator", idle_runtime_coordinator)
    agent._nats_transport_adapter = adapter
    p1_handle = None
    p1_streams: list[str] = []
    try:
        from tests.live_protocol1_work_support import (
            delete_live_protocol1_streams,
            ensure_live_protocol1_streams,
            publish_live_protocol1_task_request,
            publish_live_protocol1_task_steer,
            start_live_agent_protocol1_work,
        )

        await adapter.connect()
        agent.team_comms = TeamComms(team_id=team, nats_adapter=adapter)
        assert adapter._js is not None
        p1_streams = await ensure_live_protocol1_streams(adapter._js, team, agent_ids=[agent.id])
        p1_handle = await start_live_agent_protocol1_work(
            agent,
            js=adapter._js,
            tmp_path=tmp_path,
            default_edge="web",
            subscribe_inbox=True,
            subscribe_control=True,
        )

        await publish_live_protocol1_task_request(
            js=adapter._js,
            team_id=team,
            manager_id=agent.id,
            task_id="first",
            instructions="first",
            person_id="owner",
        )
        await asyncio.wait_for(provider.entered.wait(), 5)
        assert agent.is_executing

        # A message in another conversation: admitted to the task queue and acknowledged.
        await publish_live_protocol1_task_request(
            js=adapter._js,
            team_id=team,
            manager_id=agent.id,
            task_id="second",
            instructions="second",
            person_id="owner",
        )
        await _wait_until(lambda: manager.get_task_info("second") is not None, 3)

        # A message in the same conversation: accepted as protocol 1 task.steer guidance while stuck.
        await publish_live_protocol1_task_steer(
            js=adapter._js,
            team_id=team,
            target_agent_id=agent.id,
            task_id="first",
            steer_id="steer_first",
            text="Draft the email instead of sending it.",
        )
        await _wait_until(lambda: bool(agent._pending_proactive_task_steering.get("first")), 5)
        assert agent._pending_proactive_task_steering["first"][0].guidance_text == (
            "Draft the email instead of sending it."
        )

        # Both messages were handled while the model call was still held.
        # An invocation that holds up delivery fails the bounded waits above;
        # a short scheduling pause on a shared CI host does not change this.
        assert not provider.release.is_set() and provider.calls == 1
        assert agent.is_executing and not completed

        # When the stuck call ends, the queued task runs next.
        provider.release.set()
        await asyncio.wait_for(provider.second_call.wait(), 5)
        await _wait_until(lambda: completed == ["first", "second"], 5)
    finally:
        agent._should_exit.set()
        provider.release.set()
        if p1_handle is not None:
            await p1_handle.stop()
        if p1_streams and adapter._js is not None:
            await delete_live_protocol1_streams(adapter._js, p1_streams)
        pending = getattr(agent, "_pending_work_task", None)
        if pending is not None:
            await asyncio.gather(pending, return_exceptions=True)
        await adapter.close()
