"""A model reply that was cut off or filtered is never treated as finished.

A small local HTTP server plays the provider, so each test runs UA's real model
adapters (OpenAI Responses, Chat Completions, LiteLLM), the provider SDKs and
the the Strands loop. The cases that run Strands' own adapters pin behaviour UA
relies on; only the ``ua-responses`` ones test UA's code.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from strands import Agent, tool
from strands.models.openai import OpenAIModel
from strands.models.openai_responses import OpenAIResponsesModel
from strands.types.exceptions import MaxTokensReachedException

from custom_agents.openai_reasoning_responses_model import OpenAIReasoningResponsesModel
from custom_agents.reasoning_litellm_model import ReasoningAwareLiteLLMModel
from custom_agents.runtime_guardrails import tool_names_in_reply
from custom_agents.sdk.strands.turn_tool_stop import refuse_unfinished_reply
from custom_agents.turn_failure_runtime import fail_task_after_turn_error, task_runtime_error_message
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.runtime_context import task_work
from custom_tools.tool_stop import ToolStop
from ua_kernel.provider_errors import classify_provider_error
from ua_kernel.turn_errors import ModelReplyUnfinished

PARTIAL_TEXT = "The three risks are: first,"
CUT_OFF_ARGUMENTS = '{"path": "notes.txt", "content": "half of the'
FULL_ARGUMENTS = '{"path": "notes.txt", "content": "all of it"}'


class _Provider:
    """Serves one scripted server-sent-event body per request and keeps the requests."""

    def __init__(self) -> None:
        self.replies: list[list[dict[str, Any]]] = []
        self.requests: list[dict[str, Any]] = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - http.server's name
                body = self.rfile.read(int(self.headers["Content-Length"]))
                provider.requests.append(json.loads(body))
                events = provider.replies.pop(0)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in events:
                    name = f"event: {event['type']}\n" if "type" in event else ""
                    self.wfile.write(f"{name}data: {json.dumps(event)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *_args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def provider() -> Iterator[_Provider]:
    scripted = _Provider()
    yield scripted
    scripted.server.shutdown()
    scripted.server.server_close()


def _responses_reply(
    *, text: str = "", arguments: str | None = None, incomplete: str | None = None
) -> list[dict[str, Any]]:
    """The Responses API events of one reply; ``incomplete`` is the reason it stopped early."""

    response = {
        "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-5", "output": [],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {
            "input_tokens": 5, "output_tokens": 5, "total_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0},
        },
    }
    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": {**response, "status": "in_progress", "usage": None}}
    ]
    if text:
        events.append({
            "type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
            "content_index": 0, "delta": text, "logprobs": [],
        })
    if arguments is not None:
        call = {
            "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "save_note",
            "arguments": "", "status": "in_progress",
        }
        events += [
            {"type": "response.output_item.added", "output_index": 1, "item": call},
            {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 1,
             "delta": arguments},
        ]
        if incomplete is None:
            events.append({
                "type": "response.output_item.done", "output_index": 1,
                "item": {**call, "arguments": arguments, "status": "completed"},
            })
    status = "incomplete" if incomplete else "completed"
    final = {**response, "status": status, "incomplete_details": {"reason": incomplete} if incomplete else None}
    events.append({"type": f"response.{status}", "response": final})
    return [{**event, "sequence_number": number} for number, event in enumerate(events)]


def _chat_reply(
    *, text: str = "", arguments: str | None = None, incomplete: str | None = None
) -> list[dict[str, Any]]:
    """The Chat Completions chunks of the same reply."""

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> dict[str, Any]:
        return {
            "id": "chat_1", "object": "chat.completion.chunk", "created": 0, "model": "gpt-4.1",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    chunks = [chunk({"role": "assistant", "content": text})]
    if arguments is not None:
        chunks.append(chunk({"tool_calls": [{
            "index": 0, "id": "call_1", "type": "function",
            "function": {"name": "save_note", "arguments": arguments},
        }]}))
    finished = "tool_calls" if arguments is not None else "stop"
    reasons = {None: finished, "max_output_tokens": "length", "content_filter": "content_filter"}
    return [*chunks, chunk({}, reasons[incomplete])]


def _ua_responses(url: str) -> Any:
    return OpenAIReasoningResponsesModel(client_args={"api_key": "k", "base_url": url}, model_id="gpt-5")


def _strands_responses(url: str) -> Any:
    return OpenAIResponsesModel(client_args={"api_key": "k", "base_url": url}, model_id="gpt-4.1")


def _chat(url: str) -> Any:
    return OpenAIModel(client_args={"api_key": "k", "base_url": url}, model_id="gpt-4.1")


def _litellm(url: str) -> Any:
    return ReasoningAwareLiteLLMModel(client_args={"api_key": "k", "api_base": url}, model_id="openai/gpt-4.1")


MODEL_PATHS = pytest.mark.parametrize(
    ("build_model", "reply"),
    [
        pytest.param(_ua_responses, _responses_reply, id="ua-responses"),
        pytest.param(_strands_responses, _responses_reply, id="strands-responses"),
        pytest.param(_chat, _chat_reply, id="chat-completions"),
        pytest.param(_litellm, _chat_reply, id="litellm"),
    ],
)


def _agent(model: Any, saved: list[str]) -> Agent:
    @tool
    def save_note(path: str = "", content: str = "") -> str:
        """Save a note."""
        saved.append(content)
        return "saved"

    return Agent(model=model, tools=[save_note], callback_handler=None)


@MODEL_PATHS
@pytest.mark.parametrize("arguments", [CUT_OFF_ARGUMENTS, FULL_ARGUMENTS], ids=["half-arguments", "full-arguments"])
@pytest.mark.asyncio
async def test_a_tool_call_cut_off_by_the_output_limit_does_not_run(
    provider: _Provider, build_model: Any, reply: Any, arguments: str
) -> None:
    provider.replies = [reply(text="Saving.", arguments=arguments, incomplete="max_output_tokens"), reply(text="ok")]
    saved: list[str] = []
    agent = _agent(build_model(provider.base_url), saved)

    with pytest.raises(MaxTokensReachedException):
        await agent.invoke_async("Save the note")

    assert (saved, len(provider.requests)) == ([], 1)


@MODEL_PATHS
@pytest.mark.parametrize("arguments", [None, FULL_ARGUMENTS], ids=["text", "tool-call"])
@pytest.mark.asyncio
async def test_a_reply_stopped_by_a_safety_filter_is_reported_as_filtered(
    provider: _Provider, build_model: Any, reply: Any, arguments: str | None
) -> None:
    provider.replies = [reply(text=PARTIAL_TEXT, arguments=arguments, incomplete="content_filter"), reply(text="ok")]
    saved: list[str] = []

    result = await _agent(build_model(provider.base_url), saved).invoke_async("List the risks")

    assert (result.stop_reason, saved) == ("content_filtered", [])


@pytest.mark.parametrize(
    ("reason", "finish_reason"),
    [("max_output_tokens", "length"), ("content_filter", "content_filter"), ("a_new_reason", "length")],
)
@pytest.mark.asyncio
async def test_the_ua_responses_adapter_logs_why_a_reply_is_incomplete(
    provider: _Provider, caplog: pytest.LogCaptureFixture, reason: str, finish_reason: str
) -> None:
    provider.replies = [_responses_reply(text=PARTIAL_TEXT, arguments=CUT_OFF_ARGUMENTS, incomplete=reason)]
    state: dict[str, Any] = {}

    with caplog.at_level(logging.WARNING):
        events = [
            event
            async for event in _ua_responses(provider.base_url).stream(
                [{"role": "user", "content": [{"text": "hi"}]}], model_state=state
            )
        ]

    [stop] = [event["messageStop"]["stopReason"] for event in events if "messageStop" in event]
    assert stop == {"length": "max_tokens", "content_filter": "content_filtered"}[finish_reason]
    assert (
        f"event=openai_response_incomplete model_id=gpt-5 response_id=resp_1 reason={reason} "
        f"finish_reason={finish_reason} tool_calls_not_run=['save_note']" in caplog.text
    )
    assert "half of the" not in caplog.text
    assert state == {"response_id": "resp_1"}  # nothing is kept for replay


@pytest.mark.asyncio
async def test_a_filtered_reply_fails_the_turn_and_says_why(
    provider: _Provider, caplog: pytest.LogCaptureFixture
) -> None:
    """Before, the partial text went through the forced structured-output call and became the answer."""

    from collections import deque

    from tests.test_runtime_owner_boundaries import build_turn_owner

    provider.replies = [_responses_reply(text=PARTIAL_TEXT, incomplete="content_filter")]
    sdk = _agent(_ua_responses(provider.base_url), [])
    committed: list[Any] = []
    effects: list[Any] = []
    executor, _ = build_turn_owner(invoke=sdk.invoke_async, guidance=deque(["", ""]), committed=committed, cleared=effects)

    async def no_failover(**_kwargs: Any) -> None:
        return None

    executor.effects = replace(executor.effects, handle_provider_failure=no_failover)
    task = Task(task_id="filtered-turn", task_type=MessageMetaType.REQUEST, problem_statement="List the risks")

    with caplog.at_level(logging.WARNING), pytest.raises(ModelReplyUnfinished) as failure:
        await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())

    assert (committed, len(provider.requests)) == ([], 1)
    assert "event=model_reply_unfinished agent_id=independent task_id=filtered-turn stop_reason=content_filtered" in (
        caplog.text
    )
    message = task_runtime_error_message(failure.value, task_id="filtered-turn")
    assert "safety filter stopped the reply" in message and PARTIAL_TEXT not in message


@pytest.mark.parametrize("arguments", [None, CUT_OFF_ARGUMENTS], ids=["text", "tool-call"])
@pytest.mark.asyncio
async def test_a_reply_that_ends_without_its_final_event_is_a_dropped_connection(
    provider: _Provider, caplog: pytest.LogCaptureFixture, arguments: str | None
) -> None:
    provider.replies = [_responses_reply(text=PARTIAL_TEXT, arguments=arguments)[:-1]]
    saved: list[str] = []

    with caplog.at_level(logging.WARNING), pytest.raises(openai.APIConnectionError) as dropped:
        await _agent(_ua_responses(provider.base_url), saved).invoke_async("List the risks")

    # The SDK's own error for a connection that drops mid-reply, so a fallback model is tried.
    assert isinstance(dropped.value.__cause__, httpx2.RemoteProtocolError)
    assert classify_provider_error(dropped.value).failover_eligible
    assert saved == []
    assert "event=openai_response_no_final_event model_id=gpt-5" in caplog.text


def test_the_next_turn_tells_the_model_which_tool_call_was_cut_off(
    provider: _Provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two tasks of one conversation on a real agent, which clears the failed turn's Strands messages."""

    from tests import test_readonly_inspection_subagent as agents

    monkeypatch.setattr(agents, "_ScriptedSubagentModel", lambda _steps: _ua_responses(provider.base_url))
    cut_off = _responses_reply(text="Saving.", arguments=CUT_OFF_ARGUMENTS, incomplete="max_output_tokens")
    provider.replies = [
        json.loads(json.dumps(cut_off).replace("save_note", "file_write")),
        _responses_reply(text=PARTIAL_TEXT, incomplete="content_filter"),
    ]
    agent, _layout = agents._build_real_agent(tmp_path, monkeypatch, agent_type="TeamArchitect")
    told: list[str] = []

    async def send_error(_agent: Any, _task: Any, _header: Any, _meta: Any, message: str, **_kwargs: Any) -> None:
        told.append(message)

    monkeypatch.setattr(type(agent), "send_task_error_response", send_error)

    async def run_two_tasks() -> None:
        for task_id in ("task_1", "task_2"):
            task = agents._bind_verified_person_task(agent, task_id=task_id, person_id=agents.ALICE)
            info = agent.task_manager.get_task_info(task_id)
            info.meta.conversation_id = "conversation"
            agent.stores.conversation_store.append_turn(
                conversation_id="conversation", task_id=task_id, followup_to_task_id=None, owner_agent_id=agent.id,
                requester_name=None, requester_id=None, correlation_id=None, problem_text="Inspect files",
                owner_named_agent_type="TeamArchitect", requester_type="user_req",
                owner_canonical_user_id=agents.ALICE,
            )
            with task_work(task_id), pytest.raises(ModelReplyUnfinished) as failure:
                await agent.process_llm_interaction(task, info.header, info.meta)
            with task_work(task_id):
                await fail_task_after_turn_error(agent, task_id, info, failure.value)

    asyncio.run(run_two_tasks())

    note = "reached its output limit before completing this request"
    names = "These tool calls did not run: file_write."
    assert note in told[0] and names in told[0]
    assert names not in json.dumps(provider.requests[0]) and names in json.dumps(provider.requests[1])


@pytest.mark.parametrize(
    ("call", "name"),
    [
        ({"name": "file_write", "input": {}}, "file_write"),
        ({"name": "call_tool", "input": {"name": "file_write", "arguments": {}}}, "file_write"),
        ({"name": "call_tool", "input": {}}, "call_tool"),  # cut off before the name could be read
    ],
)
def test_a_refused_reply_names_the_tools_it_wanted_to_run(call: dict[str, Any], name: str) -> None:
    answer = {"toolUse": {"toolUseId": "2", "name": "ModelAgentTurnDecision", "input": {}}}
    message = {"role": "assistant", "content": [{"text": "Saving."}, {"toolUse": {"toolUseId": "1", **call}}, answer]}
    assert tool_names_in_reply(message) == [name]

    filtered = SimpleNamespace(stop_reason="content_filtered", message=message)
    with pytest.raises(ModelReplyUnfinished, match=f"These tool calls did not run: {name}."):
        refuse_unfinished_reply(filtered, ToolStop(agent_id="agent", task_id="first"), logging.getLogger("tests"))


@pytest.mark.parametrize("stop_reason", ["malformed_model_output", "malformed_tool_use"])
def test_a_reply_the_provider_calls_broken_is_not_an_answer(stop_reason: str) -> None:
    broken = SimpleNamespace(stop_reason=stop_reason, message={"role": "assistant", "content": [{"text": "half"}]})
    with pytest.raises(ModelReplyUnfinished, match="Send the request again"):
        refuse_unfinished_reply(broken, ToolStop(agent_id="agent", task_id="first"), logging.getLogger("tests"))


def _turn_owner(invoke: Any, guidance: list[str], committed: list[Any]) -> tuple[Any, Any, Task]:
    from collections import deque

    from tests.test_runtime_owner_boundaries import build_turn_owner

    executor, good = build_turn_owner(invoke=invoke, guidance=deque(guidance), committed=committed, cleared=[])
    return executor, good, Task(task_id="first", task_type=MessageMetaType.REQUEST, problem_statement="Old goal")


def _unfinished(reason: str) -> Any:
    """What Strands does with a reply that ended early: it raises at the output limit and returns the rest."""

    if reason == "max_tokens":
        raise MaxTokensReachedException("limit")
    return SimpleNamespace(stop_reason=reason, structured_output=None, state={})


EARLY_ENDS = pytest.mark.parametrize("reason", ["content_filtered", "max_tokens"])


@EARLY_ENDS
@pytest.mark.asyncio
async def test_a_correction_sent_during_an_unfinished_reply_is_still_answered(reason: str) -> None:
    prompts: list[Any] = []

    async def invoke(prompt: Any, **_kwargs: Any) -> Any:
        prompts.append(prompt)
        return _unfinished(reason) if len(prompts) == 1 else good

    committed: list[Any] = []
    executor, good, task = _turn_owner(invoke, ["", "Use the new goal", ""], committed)
    await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())
    assert (len(prompts), len(committed)) == (2, 1) and "Use the new goal" in str(prompts[1])


@pytest.mark.asyncio
async def test_the_output_limit_is_not_taken_for_a_provider_failure() -> None:
    """The error names the tools that did not run; a name like this one is not a rate limit."""

    async def invoke(_prompt: Any, *, invocation_state: dict[str, Any], **_kwargs: Any) -> Any:
        invocation_state["request_state"] = {"output_limit_cut_off_tools": ["set_throttle_rate"]}
        raise MaxTokensReachedException("limit")

    executor, _, task = _turn_owner(invoke, ["", ""], [])  # its failover effect fails the test when called
    with pytest.raises(ModelReplyUnfinished, match="did not run: set_throttle_rate"):
        await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())


@pytest.mark.parametrize("incomplete", ["content_filter", "max_output_tokens"])
@pytest.mark.parametrize("corrected", [True, False])
@pytest.mark.asyncio
async def test_a_resumed_turn_reads_a_correction_before_it_fails(
    provider: _Provider, monkeypatch: pytest.MonkeyPatch, incomplete: str, corrected: bool
) -> None:
    """On a real Strands agent, whose conversation must still be one the provider accepts."""

    from custom_agents import task_steering_runtime, worker_steering_hold

    guidance = ["Use the new goal", ""] if corrected else [""]

    async def next_guidance(*_args: Any) -> str:
        return guidance.pop(0)

    async def no_hold(*_args: Any, **_kwargs: Any) -> str:
        return "clear"

    monkeypatch.setattr(task_steering_runtime, "consume_pending_proactive_guidance_message", next_guidance)
    monkeypatch.setattr(worker_steering_hold, "wait_for_steering_hold_before_commit", no_hold)
    monkeypatch.setattr(
        worker_steering_hold,
        "attach_hold_registry_to_task_manager",
        lambda _agent: SimpleNamespace(mark_turn_active=lambda _id: None, mark_turn_ended=lambda _id: None),
    )
    provider.replies = [
        _responses_reply(text="Saving.", arguments=CUT_OFF_ARGUMENTS, incomplete=incomplete),
        _responses_reply(text="Done with the new goal"),
    ]
    saved: list[str] = []
    session: Any = SimpleNamespace(
        task_id="first", strands_agent=_agent(_ua_responses(provider.base_url), saved), invoke_kwargs={},
        callback_handler=lambda **_kwargs: None,
    )
    agent = SimpleNamespace(id="agent", logger=logging.getLogger("tests"))
    call = task_steering_runtime._call_until_guidance_read(
        agent, session, "go", ToolStop(agent_id="agent", task_id="first")
    )
    if not corrected:
        with pytest.raises(ModelReplyUnfinished):
            await call
        assert (len(provider.requests), saved) == (1, [])
        return

    assert "Done with the new goal" in str(await call)
    second = provider.requests[1]["input"]
    assert "Use the new goal" in json.dumps(second[-1]) and saved == []
    # No call without its result, which the provider would refuse.
    assert {item.get("call_id") for item in second if item.get("type") == "function_call"} == {
        item.get("call_id") for item in second if item.get("type") == "function_call_output"
    }
