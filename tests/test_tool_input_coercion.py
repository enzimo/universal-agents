from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent, HookProvider, HookRegistry
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from access_catalog.tool_use_unwrap import original_tool_use_for, record_original_tool_use
from custom_agents.tool_input_coercion import (
    TOOL_INPUT_COERCION_HOOK_ORDER,
    ToolInputCoercionHook,
    coerce_json_string_inputs,
)
from custom_agents.access_runtime import ACCESS_HOOK_ORDER
from custom_agents.tool_calling import CALL_TOOL_HOOK_ORDER
from custom_agents.tool_loading import ON_REQUEST_TOOL_HOOK_ORDER


def _crawl4ai_like_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "$defs": {
            "CrawlerRunConfig": {
                "type": "object",
                "properties": {
                    "wait_for": {"type": "string"},
                    "delay_before_return_html": {"type": "number"},
                    "headers": {"type": "object"},
                },
            },
        },
        "properties": {
            "urls": {"type": "array", "items": {"type": "string"}},
            "crawler_config": {
                "anyOf": [
                    {"$ref": "#/$defs/CrawlerRunConfig"},
                    {"type": "null"},
                ],
            },
            "tags": {"type": ["array", "null"], "items": {"type": "string"}},
            "body": {"anyOf": [{"type": "string"}, {"type": "object"}]},
            "note": {"type": "string"},
        },
        "required": ["urls"],
    }


def test_coerce_json_string_inputs_handles_arrays_refs_nested_and_safety_guards():
    schema = _crawl4ai_like_schema()
    raw = {
        "urls": '["https://example.com/post/1"]',
        "crawler_config": '{"wait_for": "css:article", "delay_before_return_html": 3}',
        "tags": '["alpha", "beta"]',
        "body": '{"keep": "as_string_because_string_is_allowed"}',
        "note": '["also_string"]',
    }

    coerced, fields = coerce_json_string_inputs(raw, schema)

    # Original mapping is never mutated.
    assert isinstance(raw["urls"], str)
    assert isinstance(raw["crawler_config"], str)
    # Coerced values match expected types.
    assert coerced["urls"] == ["https://example.com/post/1"]
    assert coerced["crawler_config"] == {"wait_for": "css:article", "delay_before_return_html": 3}
    assert coerced["tags"] == ["alpha", "beta"]
    # Parameters whose schema accepts "string" are never coerced.
    assert coerced["body"] == '{"keep": "as_string_because_string_is_allowed"}'
    assert coerced["note"] == '["also_string"]'
    assert fields == ["urls", "crawler_config", "tags"]


def test_coerce_json_string_inputs_nested_and_non_json_rejected():
    schema = _crawl4ai_like_schema()

    # Nested stringified object inside an already-dict argument coerces cleanly.
    coerced, fields = coerce_json_string_inputs(
        {
            "urls": ["https://example.com/a"],
            "crawler_config": {"wait_for": "css:article", "headers": '{"Accept": "text/html"}'},
        },
        schema,
    )
    assert coerced["crawler_config"]["headers"] == {"Accept": "text/html"}
    assert fields == ["crawler_config.headers"]

    # Non-JSON plain text and mismatched JSON types stay untouched for normal validation errors.
    bad_inputs = {
        "urls": "https://example.com/plain-url-not-json",
        "crawler_config": '["list_not_object"]',
        "tags": "123",
    }
    unchanged, bad_fields = coerce_json_string_inputs(bad_inputs, schema)
    assert unchanged == bad_inputs
    assert bad_fields == []


def test_hook_order_runs_after_tool_resolution_and_before_access_hook():
    assert CALL_TOOL_HOOK_ORDER < ON_REQUEST_TOOL_HOOK_ORDER < TOOL_INPUT_COERCION_HOOK_ORDER < 0.0 < ACCESS_HOOK_ORDER


def test_hook_preserves_original_tool_use_logs_field_names_only_and_skips_structured_output(caplog):
    agent = SimpleNamespace(id="agent-1")
    hook = ToolInputCoercionHook(agent)
    fake_mcp_tool = SimpleNamespace(
        tool_name="crawl4ai_crawl",
        tool_spec={"name": "crawl4ai_crawl", "inputSchema": {"json": _crawl4ai_like_schema()}},
    )

    # Simulate a CallToolHook rewrite pointing back to the original call_tool block.
    original_block = {
        "toolUseId": "tu_1",
        "name": "call_tool",
        "input": {"name": "crawl4ai_crawl", "inputs": {"urls": '["https://example.com/secret-token-xyz"]'}},
    }
    rewritten_by_call_tool = {
        "toolUseId": "tu_1",
        "name": "crawl4ai_crawl",
        "input": {"urls": '["https://example.com/secret-token-xyz"]'},
    }
    invocation_state: dict[str, Any] = {}
    record_original_tool_use(invocation_state, rewritten_by_call_tool, original_block)

    event = BeforeToolCallEvent(
        agent=SimpleNamespace(),
        selected_tool=fake_mcp_tool,
        tool_use=rewritten_by_call_tool,
        invocation_state=invocation_state,
    )

    with caplog.at_level(logging.WARNING, logger="custom_agents.tool_input_coercion"):
        hook.before_tool_call(event)

    assert event.tool_use is not rewritten_by_call_tool
    assert event.tool_use["input"]["urls"] == ["https://example.com/secret-token-xyz"]
    assert isinstance(rewritten_by_call_tool["input"]["urls"], str)
    assert original_tool_use_for(event.tool_use, invocation_state) is original_block
    assert any("event=tool_input_json_coerced" in rec.message and "fields=urls" in rec.message for rec in caplog.records)
    # Never log raw argument values.
    assert all("secret-token-xyz" not in rec.message for rec in caplog.records)

    # StructuredOutputTool is never coerced.
    from pydantic import BaseModel

    class _Decision(BaseModel):
        items: list[str]

    structured = StructuredOutputTool(_Decision)
    so_use = {"toolUseId": "tu_so", "name": "_Decision", "input": {"items": '["a"]'}}
    so_event = BeforeToolCallEvent(
        agent=SimpleNamespace(),
        selected_tool=structured,
        tool_use=so_use,
        invocation_state={},
    )
    hook.before_tool_call(so_event)
    assert so_event.tool_use is so_use
    assert so_event.tool_use["input"]["items"] == '["a"]'


@pytest.mark.asyncio
async def test_direct_strands_tool_call_succeeds_with_json_string_list_and_object_before_access_check():
    """End-to-end Strands ToolExecutor run: JSON-encoded list/object coerces before +inf hook and passes Strands validation."""
    received: dict[str, Any] = {}
    observed_at_access_hook: dict[str, Any] = {}

    @tool
    def fetch_urls(urls: list[str], config: dict[str, Any] | None = None) -> str:
        """Fetch URLs with optional config."""
        received["urls"] = urls
        received["config"] = config
        return f"fetched:{len(urls)}:{(config or {}).get('wait_for')}"

    class _ObserverAccessHook(HookProvider):
        def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
            registry.add_callback(BeforeToolCallEvent, self._check, order=ACCESS_HOOK_ORDER)

        def _check(self, event: BeforeToolCallEvent) -> None:
            observed_at_access_hook["input"] = event.tool_use["input"]

    class _OneShotModel:
        stateful = False

        def __init__(self) -> None:
            self.calls = 0

        def get_config(self) -> dict[str, Any]:
            return {}

        def update_config(self, **kwargs: Any) -> None:
            del kwargs

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            del messages, tool_specs, system_prompt, kwargs
            self.calls += 1
            if self.calls == 1:
                yield {"messageStart": {"role": "assistant"}}
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "tu_direct_1", "name": "fetch_urls"}}}}
                yield {
                    "contentBlockDelta": {
                        "delta": {
                            "toolUse": {
                                "input": (
                                    '{"urls": "[\\"https://example.com/1\\", \\"https://example.com/2\\"]", '
                                    '"config": "{\\"wait_for\\": \\"css:article\\"}"}'
                                )
                            }
                        }
                    }
                }
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                yield {"messageStart": {"role": "assistant"}}
                yield {"contentBlockDelta": {"delta": {"text": "done"}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}

    agent_holder = SimpleNamespace(id="agent-e2e")
    strands_agent = Agent(
        model=_OneShotModel(),
        tools=[fetch_urls],
        hooks=[ToolInputCoercionHook(agent_holder), _ObserverAccessHook()],
        callback_handler=None,
    )

    result = await strands_agent.invoke_async("read these")
    assert "done" in str(result)
    # Access hook (at +inf) saw the already-coerced structured values.
    assert observed_at_access_hook["input"] == {
        "urls": ["https://example.com/1", "https://example.com/2"],
        "config": {"wait_for": "css:article"},
    }
    # Strands validated and passed the structured values to the tool function.
    assert received == {
        "urls": ["https://example.com/1", "https://example.com/2"],
        "config": {"wait_for": "css:article"},
    }
    # Original assistant message in agent.messages stayed untouched.
    assistant_tool_use = strands_agent.messages[1]["content"][0]["toolUse"]
    assert isinstance(assistant_tool_use["input"]["urls"], str)
