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
from custom_agents.context_cache_diagnostics import count_offloaded_tool_events
from custom_agents.filtered_tool_result_context import FilteredToolResultConversationManager
from custom_agents.sdk.strands.mcp import BrokeredMCPClient
from custom_agents.token_estimation import count_text_tokens
from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader, TaskAwareWorkspaceStorage
from custom_agents.tool_script_runtime import _result_value
from custom_agents.turn_provenance import inspect_strands_messages_provenance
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
async def test_structured_content_comes_first_and_never_repeats_text(ask_server: Any) -> None:
    picture = types.ImageContent(type="image", data="aGk=", mimeType="image/png")
    text = types.TextContent(type="text", text='{"left": 7}')

    blank = types.TextContent(type="text", text=" ")
    mixed = await ask_server(types.CallToolResult(content=[blank, picture], structuredContent={"left": 7}))
    assert [next(iter(block)) for block in mixed] == ["text", "image"]
    # A tool script reads the first block as the tool's answer.
    assert _result_value({"content": mixed}) == ({"left": 7}, [])
    assert await ask_server(types.CallToolResult(content=[text], structuredContent={"left": 7})) == [
        {"text": '{"left": 7}'}
    ]


IMAGE = {"image": {"format": "png", "source": {"bytes": b"png"}}}
CHINESE = "第一步完成。\n" * 4000
LOG = "\n".join(f"step {number} went fine" for number in range(4000)) + "\nERROR: disk quota exceeded"


def _run_offloader(
    tmp_path: Path, content: list[dict[str, Any]], *, hygiene: bool = False, status: str = "success", limit: int = 2000
) -> tuple[Any, Any, _Model]:
    bind_task("task_large_result")
    model = _Model()
    # Plain lines: the noise filters leave them alone, so only the per-call limit applies.
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=limit,
        model=model,
        artifact_root=tmp_path / "tool_results",
        inner_loop_context={"enabled": hygiene},
    )
    event = AfterToolCallEvent(
        agent=SimpleNamespace(model=model),
        selected_tool=SimpleNamespace(tool_name="build"),
        tool_use={"name": "build", "toolUseId": "call-1", "input": {}},
        invocation_state={"request_state": {}},
        result={"toolUseId": "call-1", "status": status, "content": content},
    )
    offloader._after_tool_call(event)
    return offloader, event, model


def test_the_preview_of_a_saved_result_keeps_the_start_and_the_end(tmp_path: Path) -> None:
    offloader, event, model = _run_offloader(tmp_path, [{"text": LOG}, IMAGE])

    payload = json.loads(event.result["content"][0]["text"])
    preview = payload["preview"]
    assert preview.startswith("step 0 went fine") and preview.endswith("ERROR: disk quota exceeded")
    assert "characters left out" in preview
    assert count_text_tokens(model, preview) <= offloader.config.preview_tokens
    assert Path(payload["blocks"][0]["path"]).read_text() == LOG
    assert event.result["content"][1:] == [IMAGE]


def test_a_large_result_that_cannot_be_saved_is_still_limited(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "tool_results").write_text("a file where the folder should be")

    with caplog.at_level(logging.WARNING):
        offloader, event, model = _run_offloader(tmp_path, [{"text": LOG}, IMAGE])

    text, kept_image = event.result["content"]
    payload = json.loads(text["text"])
    assert (event.result["status"], kept_image) == ("success", IMAGE)
    assert count_text_tokens(model, text["text"]) <= 2000
    assert payload["preview"].startswith("step 0 went fine")
    assert payload["preview"].endswith("ERROR: disk quota exceeded")
    assert "could not be saved" in payload["message"]
    assert "artifact_manifest_path" not in payload and "inspect_tool_result_artifact" not in text["text"]
    assert "event=tool_result_save_failed tool=build toolUseId=call-1" in caplog.text
    shortened = event.result
    offloader._after_tool_call(event)
    assert event.result is shortened


@pytest.mark.parametrize("can_save", [True, False])
def test_the_limit_holds_for_text_as_the_model_gets_it(tmp_path: Path, can_save: bool) -> None:
    """Quoted as ASCII-only JSON, these characters take several times more tokens than they do as text."""

    if not can_save:
        (tmp_path / "tool_results").write_text("a file where the folder should be")
    _, event, model = _run_offloader(tmp_path, [{"text": CHINESE + "\udcff"}])

    text = event.result["content"][0]["text"]
    assert count_text_tokens(model, text) <= 2000
    assert "第一步完成" in text
    text.encode("utf-8")  # a lone surrogate would make the provider request fail


@pytest.fixture
def disk_fills_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """The noise filters can still save single blocks; saving the whole result after them fails."""

    def disk_full(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(TaskAwareWorkspaceStorage, "store_result", disk_full)


PAGE = "<!DOCTYPE html><html><body>" + "<div class='row'><span>cell</span></div>" * 900 + "</body></html>"


@pytest.mark.usefixtures("disk_fills_up")
def test_a_block_saved_before_the_failure_keeps_its_pointer(tmp_path: Path) -> None:
    _, event, _ = _run_offloader(tmp_path, [{"text": PAGE}, {"text": LOG}], hygiene=True, limit=6000)

    unsaved, page_stub = [json.loads(block["text"]) for block in event.result["content"]]
    assert Path(page_stub["artifact_manifest_path"]).is_file()
    assert unsaved["preview"].startswith("step 0") and "artifact_manifest_path" not in unsaved["preview"]


def test_a_failed_save_does_not_mark_a_clean_tool_script_as_external(tmp_path: Path) -> None:
    (tmp_path / "tool_results").write_text("a file where the folder should be")
    script_result = json.dumps({"calls": [{"tool": "file_read"}], "result": LOG})
    _, event, _ = _run_offloader(tmp_path, [{"text": script_result}])
    messages = [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "call-1", "name": "run_tool_script", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": event.result}]},
    ]

    _, tainted, sources = inspect_strands_messages_provenance(messages, trust_durable_for_offloaded_scripts=True)
    assert (tainted, list(sources)) == (False, [])


@pytest.mark.usefixtures("disk_fills_up")
@pytest.mark.parametrize("pages", [15, 200])
def test_the_limit_holds_with_many_blocks_saved_before_the_failure(tmp_path: Path, pages: int) -> None:
    _, event, model = _run_offloader(tmp_path, [*[{"text": PAGE}] * pages, {"text": LOG}], hygiene=True, limit=9000)

    [text] = [block["text"] for block in event.result["content"]]
    payload = json.loads(text)
    assert count_text_tokens(model, text) <= 9000
    *paths, last = payload["saved_parts"]
    if pages == 15:
        paths.append(last)
        assert len(paths) == pages
    else:
        assert last == f"{pages - len(paths)} more saved parts are not listed"
    assert paths and all(Path(path).is_file() for path in paths)
    assert "inspect_tool_result_artifact" in payload["mitigation_hints"][-1]


@pytest.mark.parametrize("can_save", [True, False])
def test_a_large_failed_result_holds_only_text(tmp_path: Path, can_save: bool) -> None:
    """Anthropic refuses a failed result with a picture, now and in every later call of the conversation."""

    if not can_save:
        (tmp_path / "tool_results").write_text("a file where the folder should be")
    _, event, _ = _run_offloader(tmp_path, [{"text": LOG}, IMAGE], status="error")

    assert event.result["status"] == "error"
    assert [list(block) for block in event.result["content"]] == [["text"]]


@pytest.mark.usefixtures("disk_fills_up")
def test_a_picture_never_becomes_preview_text(tmp_path: Path) -> None:
    _, event, _ = _run_offloader(tmp_path, [*[{"text": PAGE}] * 15, IMAGE], hygiene=True, limit=6000)

    text, picture = event.result["content"]
    assert picture == IMAGE and json.loads(text["text"])["preview"] == ""


def test_a_lost_result_is_counted_and_never_called_saved_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as broken:
        broken.setattr(TaskAwareWorkspaceStorage, "store_result", lambda *_a, **_k: (_ for _ in ()).throw(OSError("full")))
        offloader, event, model = _run_offloader(tmp_path, [{"text": LOG}])

    assert count_offloaded_tool_events(event.invocation_state) == 1
    [lost] = event.invocation_state["request_state"]["tool_result_budget_events"]
    assert (lost["saved"], lost["error_type"], lost["tool_name"]) == (False, "OSError", "build")

    # Saving works again, and the context must shrink: twice, because the second replaces the first's text.
    manager = FilteredToolResultConversationManager(model=model, storage=offloader.storage)
    messages = [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "call-1", "name": "build", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": event.result}]},
    ]
    for _ in range(2):
        manager._aggressively_reduce_tool_results(
            SimpleNamespace(model=model), messages, target_tokens=0, skip_tool_result_ids=set(),
            preserve_recent=False, require_seen=False,
        )
        payload = json.loads(messages[1]["content"][0]["toolResult"]["content"][0]["text"])
        assert payload["message"].startswith("Only the shortened form of this result was saved")
        assert Path(payload["artifact_manifest_path"]).is_file()
