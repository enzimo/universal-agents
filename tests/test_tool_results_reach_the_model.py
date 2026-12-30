"""A tool's result reaches the model: data-only MCP answers, and large results that cannot be saved."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp import types
from strands import Agent
from strands.hooks import AfterToolCallEvent
from strands.models.model import Model
from strands.tools.mcp.mcp_agent_tool import MCPAgentTool

from custom_agents import access_runtime
from custom_agents.sdk.strands.mcp import BrokeredMCPClient
from custom_agents.token_estimation import count_text_tokens
from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader
from custom_messages.contracts.mcp_v1 import MCPInvocationResponseV1, MCPToolResultV1
from storage.config import resolve_storage_settings
from tests.change_approval_support import SignedTaskManager, use_signed_contexts
from tests.task_work_support import bind_task


class _Model(Model):
    """Calls ``tool_name`` once, then answers; keeps the messages it was sent."""

    def __init__(self, tool_name: str = "") -> None:
        self.tool_name = tool_name
        self.sent: list[Any] = []

    def update_config(self, **_config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted"}

    async def structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
        raise NotImplementedError
        yield

    async def stream(self, messages: Any, *_args: Any, **_kwargs: Any) -> Any:
        self.sent.append(json.loads(json.dumps(messages, default=str)))
        yield {"messageStart": {"role": "assistant"}}
        if len(self.sent) == 1:
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "call-1", "name": self.tool_name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        yield {"contentBlockDelta": {"delta": {"text": "done"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.fixture
def ask_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Run one MCP call through the broker contract and a real Strands agent; returns what the model read."""

    use_signed_contexts(monkeypatch)
    runtime_agent = SimpleNamespace(
        id="agent_web",
        team_id="team_ua",
        is_team_lead=False,
        named_agent_type="WebResearchAgent",
        authorization_config={"enabled": False},
        task_manager=SignedTaskManager(
            team_id="team_ua",
            person_id="user_a",
            storage_settings=resolve_storage_settings(
                {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}}
            ),
            roles=("member",),
            task_id="task_mcp",
        ),
    )
    monkeypatch.setattr("custom_tools.runtime_context.get_agent_ref", lambda: runtime_agent)

    async def ask(server_result: types.CallToolResult) -> list[dict[str, Any]]:
        client = BrokeredMCPClient(
            connection_id="mcp_conn_test_1234",
            record_digest="a" * 64,
            tool_name_prefix="shop",
            tool_timeout_seconds=30,
            named_agent_type="WebResearchAgent",
        )

        async def broker(_suffix: str, _payload: Any) -> dict[str, Any]:
            answer = MCPInvocationResponseV1(result=MCPToolResultV1.from_sdk_result(server_result))
            return json.loads(answer.model_dump_json(by_alias=True, exclude_none=True))

        monkeypatch.setattr(client, "_post", broker)
        definition = types.Tool(name="stock", description="Stock levels", inputSchema={"type": "object"})
        model = _Model("shop_stock")
        agent = Agent(
            model=model,
            tools=[MCPAgentTool(definition, client, name_override="shop_stock")],
            callback_handler=None,
        )
        await agent.invoke_async("How much is left?")
        [block] = model.sent[1][-1]["content"]
        return block["toolResult"]["content"]

    yield ask
    access_runtime._runtime_access.cache_clear()


@pytest.mark.parametrize("value", [{"left": 7, "due": None}, [{"left": 7}], 0, False, "", []])
@pytest.mark.asyncio
async def test_an_mcp_answer_with_only_structured_content_reaches_the_model(
    ask_server: Any, caplog: pytest.LogCaptureFixture, value: Any
) -> None:
    with caplog.at_level(logging.INFO):
        [block] = await ask_server(types.CallToolResult(content=[], structuredContent=value))

    assert json.loads(block["text"]) == value
    assert "event=mcp_structured_result_as_text connection_id=mcp_conn_test_1234 operation=stock" in caplog.text


@pytest.mark.asyncio
async def test_structured_content_joins_a_picture_but_never_repeats_text(ask_server: Any) -> None:
    picture = types.ImageContent(type="image", data="aGk=", mimeType="image/png")
    text = types.TextContent(type="text", text='{"left": 7}')

    with_picture = await ask_server(types.CallToolResult(content=[picture], structuredContent={"left": 7}))
    assert [next(iter(block)) for block in with_picture] == ["image", "text"]
    assert await ask_server(types.CallToolResult(content=[text], structuredContent={"left": 7})) == [
        {"text": '{"left": 7}'}
    ]


LOG = "\n".join(f"step {number} went fine" for number in range(4000)) + "\nERROR: disk quota exceeded"


def _run_offloader(tmp_path: Path, content: list[dict[str, Any]], *, limit: int = 2000) -> tuple[Any, Any, _Model]:
    bind_task("task_large_result")
    model = _Model()
    # Plain lines: the noise filters leave them alone, so only the per-call limit applies.
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=limit,
        model=model,
        artifact_root=tmp_path / "tool_results",
        inner_loop_context={"enabled": False},
    )
    event = AfterToolCallEvent(
        agent=SimpleNamespace(model=model),
        selected_tool=SimpleNamespace(tool_name="build"),
        tool_use={"name": "build", "toolUseId": "call-1", "input": {}},
        invocation_state={"request_state": {}},
        result={"toolUseId": "call-1", "status": "error", "content": content},
    )
    offloader._after_tool_call(event)
    return offloader, event, model


def test_the_preview_of_a_saved_result_keeps_the_start_and_the_end(tmp_path: Path) -> None:
    offloader, event, model = _run_offloader(tmp_path, [{"text": LOG}])

    payload = json.loads(event.result["content"][0]["text"])
    preview = payload["preview"]
    assert preview.startswith("step 0 went fine") and preview.endswith("ERROR: disk quota exceeded")
    assert "characters left out" in preview
    assert count_text_tokens(model, preview) <= offloader.config.preview_tokens
    assert Path(payload["blocks"][0]["path"]).read_text() == LOG


def test_a_large_result_that_cannot_be_saved_is_still_limited(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "tool_results").write_text("a file where the folder should be")
    image = {"image": {"format": "png", "source": {"bytes": b"png"}}}

    with caplog.at_level(logging.WARNING):
        offloader, event, model = _run_offloader(tmp_path, [{"text": LOG}, image])

    text, kept_image = event.result["content"]
    payload = json.loads(text["text"])
    assert (event.result["status"], kept_image) == ("error", image)
    assert count_text_tokens(model, text["text"]) <= 2000
    assert payload["preview"].startswith("step 0 went fine")
    assert payload["preview"].endswith("ERROR: disk quota exceeded")
    assert "could not be saved" in payload["message"]
    assert "artifact_manifest_path" not in payload and "inspect_tool_result_artifact" not in text["text"]
    assert "event=tool_result_save_failed tool=build toolUseId=call-1" in caplog.text
    # The limit holds for the text as sent: quoted as JSON, this script is several times longer.
    _, wide_event, _ = _run_offloader(tmp_path, [{"text": "第一步完成。\n" * 4000}])
    assert count_text_tokens(model, wide_event.result["content"][0]["text"]) <= 2000

    shortened = event.result
    offloader._after_tool_call(event)
    assert event.result is shortened
