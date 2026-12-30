"""A model reply that was cut off or filtered is never treated as finished.

A small local HTTP server plays the provider, so each test runs UA's real model
adapters (OpenAI Responses, Chat Completions, LiteLLM), the provider SDKs and
the Strands loop.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from strands import Agent, tool
from strands.models.openai import OpenAIModel
from strands.models.openai_responses import OpenAIResponsesModel
from strands.types.exceptions import MaxTokensReachedException

from custom_agents.openai_reasoning_responses_model import OpenAIReasoningResponsesModel
from custom_agents.reasoning_litellm_model import ReasoningAwareLiteLLMModel
from custom_agents.turn_failure_runtime import task_runtime_error_message
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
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
async def test_a_tool_call_cut_off_by_the_output_limit_does_not_run_and_the_model_is_told(
    provider: _Provider, build_model: Any, reply: Any, arguments: str
) -> None:
    provider.replies = [
        reply(text="Saving.", arguments=arguments, incomplete="max_output_tokens"),
        reply(text="I will send a shorter note."),
    ]
    saved: list[str] = []
    agent = _agent(build_model(provider.base_url), saved)

    with pytest.raises(MaxTokensReachedException):
        await agent.invoke_async("Save the note")

    assert saved == []
    await agent.invoke_async("Go on")
    assert "save_note's tool use was incomplete due to maximum token limits" in json.dumps(provider.requests[1])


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
    executor, _ = build_turn_owner(invoke=sdk.invoke_async, guidance=deque([""]), committed=committed, cleared=effects)

    async def no_failover(**_kwargs: Any) -> None:
        return None

    executor.effects = replace(executor.effects, handle_provider_failure=no_failover)
    task = Task(task_id="filtered-turn", task_type=MessageMetaType.REQUEST, problem_statement="List the risks")

    with caplog.at_level(logging.WARNING), pytest.raises(ModelReplyUnfinished) as failure:
        await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())

    assert (committed, len(provider.requests)) == ([], 1)
    assert "event=model_reply_unfinished agent_id=independent task_id=filtered-turn stop_reason=content_filtered" in caplog.text
    message = task_runtime_error_message(failure.value, task_id="filtered-turn")
    assert "safety filter stopped the reply" in message and PARTIAL_TEXT not in message
